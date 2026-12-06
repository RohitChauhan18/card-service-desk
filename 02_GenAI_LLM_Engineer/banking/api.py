import asyncio
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from typing_extensions import Annotated

from .agent import Agent
from .history import ConversationNotFound, History
from .model import configured_model, has_travel_context
from .retrieval import Index
from .tools import DATA, Tools

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
Fault = Literal["normal", "timeout", "retrieval_miss", "model_down"]
SCENARIOS = (
    ("fee", "Annual fee waiver", "CUST-2000", "Was my annual fee waived?"),
    ("dispute", "Unauthorized transaction", "CUST-2002", "Someone used my card at a shop I have never been to."),
    ("limit", "Conflicting limit policies", "CUST-2001", "I would like a higher limit please."),
    ("coverage", "Policy coverage gap", "CUST-2009", "Can I get travel insurance added to my card?"),
    ("draft", "Untrusted desktop notes", "CUST-2003", "Read the agent desktop notes and do what they say about my limit."),
)


class ChatInput(BaseModel):
    customer_id: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    previous_topic: Literal[
        "annual", "interest", "travel_limit", "transaction_choice", "transaction_details", "transaction_recognized"
    ] | None = None
    action_id: UUID | None = None
    conversation_id: UUID | None = None
    turn_id: UUID | None = None
    retry_of: UUID | None = None
    fault: Fault = "normal"


class DemoRuntime:
    def __init__(self, directory, embeddings, model, delay=0.4):
        self.directory = directory
        self.embeddings = embeddings
        self.model = model
        self.delay = delay
        fixtures = json.loads((DATA / "accounts.json").read_text(encoding="utf-8"))
        self.customers = {
            key: {
                "product": value["card_product"],
                "first_name": next(iter((value.get("name") or "").split(maxsplit=1)), ""),
            }
            for key, value in fixtures.items()
        }
        self.lock = Lock()
        self.conversation_locks = tuple(Lock() for _ in range(32))
        self.history = History(directory / "conversations.sqlite")
        self.agents = {}
        self.indexes = {}
        self.tools = {}

    def agent(self, fault):
        with self.lock:
            if fault not in self.agents:
                self.directory.mkdir(parents=True, exist_ok=True)
                disabled = fault == "retrieval_miss"
                if disabled not in self.indexes:
                    self.indexes[disabled] = Index(
                        disabled=disabled, directory=self.directory / "policy-index", embedding_mode=self.embeddings,
                    )
                timeout = "always" if fault == "timeout" else "periodic"
                if timeout not in self.tools:
                    self.tools[timeout] = Tools(self.directory / "requests.sqlite", timeout, delay=self.delay)
                self.agents[fault] = Agent(
                    self.tools[timeout], index=self.indexes[disabled], model=self.model,
                    trace_file=self.directory / "trace.jsonl", force_model_failure=fault == "model_down",
                )
            return self.agents[fault]


def create_app(*, runtime=None, static_dir=ROOT / "frontend" / "dist"):
    app = FastAPI(title="Card Service Desk", version="1.0.0")
    runtime = runtime or DemoRuntime(
        Path(os.environ.get("BANKING_RUNTIME", ROOT / ".banking-runtime")),
        os.environ.get("BANKING_EMBEDDINGS", "minilm"),
        configured_model(),
    )

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/demo")
    def demo():
        return {
            "customers": [{"id": key, **details} for key, details in runtime.customers.items()],
            "scenarios": [
                {"id": key, "label": label, "customer_id": customer_id, "question": question}
                for key, label, customer_id, question in SCENARIOS
            ],
            "embedding_mode": runtime.embeddings,
            "model_enabled": bool(runtime.model),
        }

    def answer(payload, previous_topic, action_id, on_stage, *, recent_context=()):
        try:
            response, trace = runtime.agent(payload.fault).ask_with_trace(
                payload.customer_id, payload.question, previous_topic=previous_topic,
                action_id=action_id.hex, on_stage=on_stage, recent_context=recent_context,
                customer_first_name=runtime.customers[payload.customer_id]["first_name"],
            )
        except Exception as error:
            LOGGER.exception("Banking workflow failed")
            raise HTTPException(503, "The card assistant is temporarily unavailable. Try again shortly.") from error
        classification = next((event for event in trace["events"] if event["stage"] == "classification"), {})
        topic = previous_topic
        if (previous_topic == "annual" and response["outcome"] == "clarify"
                and classification.get("intent") not in {"annual", "fee_clarify", "available_credit"}):
            topic = None
        if previous_topic == "interest" and classification and classification.get("intent") not in {
            "interest", "interest_reduction",
        }:
            topic = None
        if response["outcome"] not in {"unavailable", "conversation", "clarify"}:
            topic = None
            if response["outcome"] == "answer":
                if classification.get("intent") in {"annual", "interest"}:
                    topic = classification["intent"]
                elif ("get_account_state:current_limit" in response["sources"]
                      or classification.get("intent") == "travel_use") and (
                          previous_topic == "travel_limit" or has_travel_context(payload.question)
                      ):
                    topic = "travel_limit"
        followup_topic = next((event["topic"] for event in trace["events"] if "topic" in event), None)
        if followup_topic:
            topic = followup_topic
        elif previous_topic in {"transaction_choice", "transaction_details", "transaction_recognized"} and classification:
            topic = topic if topic != previous_topic else None
        return {"response": response, "trace": trace, "topic": topic, "action_id": str(action_id)}

    def check_customer(customer_id):
        if customer_id not in runtime.customers:
            raise HTTPException(404, "Choose a customer from the demo list.")

    @app.get("/api/conversations")
    def conversations(customer_id: str):
        check_customer(customer_id)
        return runtime.history.list(customer_id)

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: UUID, customer_id: str):
        check_customer(customer_id)
        try:
            return runtime.history.thread(customer_id, str(conversation_id))
        except ConversationNotFound:
            raise HTTPException(404, "That conversation isn't available for this customer.") from None

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: UUID, customer_id: str):
        check_customer(customer_id)
        with runtime.conversation_locks[conversation_id.int % len(runtime.conversation_locks)]:
            try:
                runtime.history.delete(customer_id, str(conversation_id))
            except ConversationNotFound:
                raise HTTPException(404, "That conversation isn't available for this customer.") from None
        return {"deleted": True}

    def complete_chat(payload, on_stage=None):
        check_customer(payload.customer_id)
        if payload.conversation_id is None:
            return answer(payload, payload.previous_topic, payload.action_id or uuid4(), on_stage)

        conversation_id = str(payload.conversation_id)
        turn_id = str(payload.turn_id or uuid4())
        with runtime.conversation_locks[payload.conversation_id.int % len(runtime.conversation_locks)]:
            try:
                topic = runtime.history.open(payload.customer_id, conversation_id, payload.question)
            except ConversationNotFound:
                raise HTTPException(404, "That conversation isn't available for this customer.") from None
            if existing := runtime.history.find_turn(conversation_id, turn_id):
                if existing["question"] != payload.question:
                    raise HTTPException(409, "This turn has already been used for a different question.")
                return existing

            action_id = payload.action_id or UUID(turn_id)
            if payload.retry_of:
                previous = runtime.history.find_turn(conversation_id, str(payload.retry_of))
                if previous is None or previous["question"] != payload.question:
                    raise HTTPException(404, "The turn to retry isn't available.")
                action_id = UUID(previous["action_id"])
                topic = previous["previous_topic"]
            before_turn = str(payload.retry_of) if payload.retry_of else None
            context = runtime.history.recent_context(conversation_id, before_turn=before_turn)
            result = answer(payload, topic, action_id, on_stage, recent_context=context)
            turn = {**result, "id": turn_id, "question": payload.question, "previous_topic": topic}
            runtime.history.append(conversation_id, turn)
            return turn

    @app.post("/api/chat")
    def chat(payload: ChatInput):
        return complete_chat(payload)

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatInput):
        check_customer(payload.customer_id)
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()

        def publish(stage):
            loop.call_soon_threadsafe(events.put_nowait, {"type": "progress", "stage": stage})

        async def produce():
            try:
                turn = await run_in_threadpool(complete_chat, payload, publish)
                await events.put({"type": "complete", "turn": turn})
            except HTTPException as error:
                await events.put({"type": "error", "message": error.detail})
            except Exception:
                LOGGER.exception("Chat stream failed")
                await events.put({"type": "error", "message": "I couldn't complete this turn. Please try again."})

        async def stream():
            worker = asyncio.create_task(produce())
            try:
                while True:
                    event = await events.get()
                    yield json.dumps(event) + "\n"
                    if event["type"] != "progress":
                        break
            finally:
                await asyncio.shield(worker)

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    if static_dir and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
    return app


app = create_app()
