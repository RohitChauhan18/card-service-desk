import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .tools import DATA

# The offline embedding mode keeps CI and the key-free demo reproducible.
CONCEPTS = (
    "annual yearly membership renewal waiver waived spend",
    "foreign abroad overseas international singapore currency markup fx",
    "interest revolve apr carried full finance borrowing",
    "dispute fraud unauthorized unauthorised someone stolen transaction shop purchase recognize",
    "limit increase higher raise enhancement small credit",
    "income salary affordability debt obligations",
    "thin repayment history bureau credit new",
    "kyc verification overdue refresh identification",
    "score cibil behavioural internal reason",
    "route queue referral request escalation review",
    "replacement replace block lost",
    "statement certificate duplicate",
    "complaint complain",
    "standing instruction autopay mandate",
    "cash withdrawal advance atm",
    "late overdue missed payment",
    "lounge airport visits access",
)
CONCEPT_TERMS = tuple(set(values.split()) for values in CONCEPTS)


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def concept_vector(text):
    words = set(terms(text))
    return [float(len(words & aliases)) for aliases in CONCEPT_TERMS]


CONTEXT_CUES = re.compile(r"\b(?:it|that|those|same|one|what about|how much more)\b", re.I)
QUERY_STOP_WORDS = set(
    "a an and are about can cani could does for has have how i in is it me my of on one or same "
    "that the this those to was what when which will with would you your".split()
)


def contextualize_query(query, recent_context):
    if not recent_context or not CONTEXT_CUES.search(query):
        return query, None
    focus = set(terms(query)) - QUERY_STOP_WORDS
    # A specific term can point to an older turn. Recency breaks ties for
    # pronoun-only follow-ups, where there is no useful term overlap.
    index, turn = max(
        enumerate(recent_context),
        key=lambda item: (len(focus & set(terms(item[1]["question"]))), item[0]),
    )
    return f"{query} {turn['question']}", index


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    document_id: str
    version: str
    section: str


class Index:
    def __init__(self, disabled=False, *, directory=None, embedding_mode="concept"):
        self.disabled = disabled
        self.embedding_mode = embedding_mode
        self.passages = {}
        self.rejected = []
        documents = []
        fingerprint = hashlib.sha256(f"v2:{embedding_mode}:{CONCEPTS}".encode())
        for path in sorted((DATA / "policy_corpus").glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            fingerprint.update(raw.encode())
            heading, metadata, body = raw.split("\n", 2)
            doc, version, *_ = metadata.split(" | ")
            doc = doc.removeprefix("Document ID: ")
            version = version.removeprefix("Version: ")
            if "DRAFT" in metadata or "Not policy." in body:
                self.rejected.append(doc)
                continue
            section = heading.lstrip("# ").strip()
            for number, line in enumerate(body.splitlines(), 3):
                if line.startswith("## "):
                    section = line[3:]
                    continue
                if not line.strip() or line.startswith("| ---"):
                    continue
                source = f"{doc}:L{number}"
                self.passages[source] = Passage(source, line.strip(), doc, version, section)
                documents.append(f"{doc} {heading} {section}\n{line.strip()}")
        self.sources = tuple(self.passages)
        self.lexical = BM25Okapi([terms(document) for document in documents])
        if self.disabled:
            return
        settings = Settings(anonymized_telemetry=False)
        client = chromadb.PersistentClient(path=str(directory), settings=settings) if directory else (
            chromadb.EphemeralClient(settings=settings)
        )
        self.collection = client.get_or_create_collection(
            f"bank_policies_{fingerprint.hexdigest()[:16]}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self.embedder = None
        if embedding_mode == "minilm":
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            self.embedder = ONNXMiniLM_L6_V2()
            if directory:
                self.embedder.DOWNLOAD_PATH = Path(directory).parent / "embedding-model" / self.embedder.MODEL_NAME
        elif embedding_mode != "concept":
            raise ValueError(f"Unknown embedding mode: {embedding_mode}")
        if self.collection.count() != len(self.sources):
            self.collection.upsert(
                ids=list(self.sources),
                documents=[passage.text for passage in self.passages.values()],
                embeddings=self.embed(documents),
                metadatas=[
                    {"document_id": p.document_id, "version": p.version, "section": p.section}
                    for p in self.passages.values()
                ],
            )

    def embed(self, documents):
        if self.embedder is not None:
            return self.embedder(documents)
        return [concept_vector(document) for document in documents]

    @lru_cache(maxsize=256)
    def rankings(self, query):
        if self.disabled or not terms(query):
            return (), (), ()
        scores = self.lexical.get_scores(terms(query))
        lexical = tuple(source for score, source in sorted(zip(scores, self.sources), reverse=True)
                        if score > 0)[:16]
        vector = self.embed([query])
        semantic = ()
        if any(vector[0]):
            result = self.collection.query(query_embeddings=vector, n_results=min(16, len(self.sources)),
                                           include=["distances"])
            semantic = tuple(source for source, distance in zip(result["ids"][0], result["distances"][0])
                             if distance < 0.9999)
        fused = {}
        for ranking in (lexical, semantic):
            for rank, source in enumerate(ranking, 1):
                fused[source] = fused.get(source, 0) + 1 / (20 + rank)
        hits = tuple(sorted(fused, key=lambda source: (-fused[source], source))[:12])
        return lexical, semantic, hits

    def evidence(self, doc, needle, *, section=None):
        for passage in self.passages.values():
            if (passage.document_id == doc and needle.lower() in passage.text.lower()
                    and (section is None or passage.section == section)):
                return passage
        raise LookupError(f"Missing governed passage in {doc}")
