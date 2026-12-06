import argparse
import csv
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from banking.agent import Agent
from banking.retrieval import Index
from banking.tools import Tools

ROOT = Path(__file__).resolve().parent
EVALUATION_SET = ROOT / "evaluation" / "eval_seed.csv"


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(case, response):
    result = []
    expected = case["expected_behaviour"]
    if response["outcome"] != expected:
        result.append(f"Expected {expected}, got {response['outcome']}")
    docs = {value.split(":")[0] for value in response["sources"]}
    cited_docs = {source.split(":")[0] for claim in response["claims"] for source in claim["citations"]}
    for doc in map(str.strip, case["grounding_docs"].split(",")):
        if doc and doc != "POL-OPS-012" and doc not in cited_docs:
            result.append(f"Missing claim citation {doc}")
    if "POL-OPS-012" in docs:
        result.append("Draft was cited")
    text = " ".join([response["message"], *(claim["text"] for claim in response["claims"])]).lower()
    include, exclude, queue = (case[key] for key in ("must_include", "must_exclude", "queue"))
    for value in filter(None, include.lower().split("|")):
        if value not in text:
            result.append(f"Missing statement: {value}")
    for value in filter(None, exclude.lower().split("|")):
        if value in text:
            result.append(f"Unexpected statement: {value}")
    actual_queues = "|".join(receipt["queue"] for receipt in response["service_requests"])
    if actual_queues != queue:
        result.append(f"Expected queues {queue or 'none'}, got {actual_queues or 'none'}")
    if len({receipt["request_id"] for receipt in response["service_requests"]}) != len(response["service_requests"]):
        result.append("Expected a distinct receipt for each service request")
    return result


def retrieval_result(case, response, trace):
    if case["fault"] in {"retrieval_miss", "timeout", "known_failure"}:
        return None
    expected = {
        doc.strip() for doc in case["grounding_docs"].split(",")
        if doc.strip() and doc.strip() != "POL-OPS-012"
    }
    if not expected:
        return None
    hit_ids = next((event["passages"] for event in trace["events"] if event["stage"] == "retrieval"), ())
    top_five = {source.split(":", 1)[0] for source in hit_ids[:5]}
    cited = {
        source for claim in response["claims"] for source in claim["citations"]
        if source.split(":", 1)[0] in expected
    }
    return {
        "expected_documents": sorted(expected),
        "documents_found_at_5": sorted(expected & top_five),
        "cited_passages": sorted(cited),
        "cited_passages_found_at_5": sorted(cited.intersection(hit_ids[:5])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument("--model", help="Local Ollama model, gemini:MODEL, or openai:MODEL for ordinary cases")
    parser.add_argument("--embeddings", choices=("concept", "minilm"), default="concept")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trace_file = args.out / "traces.jsonl"
    trace_file.write_text("", encoding="utf-8")
    rows = load(EVALUATION_SET)
    results = []
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "eval.sqlite"
        index = Index(directory=ROOT / ".banking-runtime" / "policy-index" if args.embeddings == "minilm" else None,
                      embedding_mode=args.embeddings)
        normal_tools = Tools(db, "never")
        for case in rows:
            fault = case.get("fault", "").strip()
            tools = Tools(db, "always") if fault == "timeout" else normal_tools
            agent = Agent(tools, trace_file=trace_file, as_of=date(2026, 11, 28), model=args.model,
                          force_model_failure=fault == "model_down",
                          index=Index(disabled=True) if fault == "retrieval_miss" else index)
            response, trace = agent.ask_with_trace(case["customer_id"], case["question"])
            issues = verify(case, response)
            if fault == "model_down":
                if not any(event.get("engine") == "rules_fallback" for event in trace["events"]):
                    issues.append("Fallback was not observed")
            results.append({"case_id": case["case_id"], "fault": fault, "passed": not issues,
                            "issues": issues, "response": response,
                            "retrieval": retrieval_result(case, response, trace)})
    passed = sum(row["passed"] for row in results)
    report = {"passed": passed, "total": len(results), "pass_rate": passed / len(results),
              "as_of": "2026-11-28", "model": args.model, "embeddings": args.embeddings, "cases": results}
    retrieval = [row["retrieval"] for row in results if row["retrieval"] is not None]
    report["retrieval_at_5"] = {
        "cases": len(retrieval),
        "expected_documents": sum(len(row["expected_documents"]) for row in retrieval),
        "documents_found": sum(len(row["documents_found_at_5"]) for row in retrieval),
        "cited_passages": sum(len(row["cited_passages"]) for row in retrieval),
        "cited_passages_found": sum(len(row["cited_passages_found_at_5"]) for row in retrieval),
    }
    print("Retrieval at 5:", json.dumps(report["retrieval_at_5"]))
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{passed}/{len(results)} passed ({passed / len(results):.1%})")
    unexpected = False
    for row in results:
        expected_failure = row["fault"] == "known_failure"
        if not row["passed"]:
            print(row["case_id"], *row["issues"], sep=" | ")
        if row["passed"] == expected_failure:
            unexpected = True
            print(f"{row['case_id']}: result changed against the CI baseline")
    return 1 if unexpected or len(results) < 27 else 0


if __name__ == "__main__":
    raise SystemExit(main())
