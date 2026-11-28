import calendar
import json
import re
import sqlite3
from datetime import date, timedelta
from threading import Lock
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from .model import PROMPT_VERSION, classify, matching_intents
from .retrieval import Index
from .tools import CustomerNotFound, UpstreamTimeout

ROUTING = "POL-SVC-006"
LIMIT = "POL-CRD-001"
FEE = "POL-FEE-007"
PRODUCT = "POL-PRD-010"
DISPUTE = "POL-SVC-005"
GOVERNANCE = "POL-GOV-009"
QUEUES = {
    "dispute": "DISPUTES", "replacement": "CARDS_URGENT",
    "statement": "SELFSERVE", "payment": "PAYMENTS", "complaint": "COMPLAINTS",
}
POLICY_REQUIRED = {
    "annual": FEE, "foreign": FEE, "cash": FEE, "late": FEE,
    "interest": PRODUCT, "lounge": PRODUCT, "limit": "POL-CRD",
    **dict.fromkeys(QUEUES, "POL-SVC"),
}
READ_ONLY_INTENTS = {"annual", "foreign", "cash", "late", "interest", "balance"}
OUTCOMES = {"answer", "decline_with_reason", "raise_request", "refuse", "unavailable", "conversation", "clarify"}
FEE_SHORTFALL = r"how much (?:more|was i short|short)|(?:what is|what's) the shortfall"
CHAT_REPLIES = (
    (r"(?:hi|hello|hey|hiya|good morning|good afternoon|good evening)(?: there)?(?: how are you)?",
     "conversation", "Hi! How can I help with your card today? You can ask about a fee, a transaction, or your credit limit."),
    (r"(?:thanks|thank you|thanks a lot|many thanks)(?: so much| for your help)?",
     "conversation", "You're welcome. Let me know if you have another question about your card."),
    (r"got it|ok|okay", "conversation", "All right. Let me know if you'd like to check anything else."),
    (r"bye|goodbye|see you", "conversation", "Take care! I'm here if you need more help with your card."),
    (r"help|can you help(?: me)?|i need (?:some )?help(?: with my card)?|what can you (?:do|help with)",
     "clarify", "Of course. What's happening with your card? For example, are you checking a fee or asking about a transaction?"),
)


def add_months(value, months):
    year, month = divmod(value.year * 12 + value.month - 1 + months, 12)
    month += 1
    return date(year, month, min(value.day, calendar.monthrange(year, month)[1]))


class Agent:
    def __init__(self, tools, *, model=None, trace_file=None, as_of=None, index=None,
                 force_model_failure=False):
        self.tools = tools
        self.model = model
        self.trace_file = trace_file
        self.as_of = as_of or date.today()
        self.index = index or Index()
        self.trace_lock = Lock()
        self.force_model_failure = force_model_failure
        graph = StateGraph(GraphState)
        graph.add_node("conversation", lambda state: state["turn"].handle_conversation(state))
        graph.add_node("account", lambda state: state["turn"].load_account(state))
        graph.add_node("retrieve", lambda state: state["turn"].retrieve(state))
        graph.add_node("interpret", lambda state: state["turn"].interpret(state))
        graph.add_node("decide", lambda state: state["turn"].decide(state))
        graph.add_node("submit_request", lambda state: state["turn"].submit_request())
        graph.add_node("validate", lambda state: state["turn"].finish(state))
        graph.add_edge(START, "conversation")
        graph.add_conditional_edges("conversation", lambda state: "validate" if state.get("response") else "account",
                                    ["validate", "account"])
        graph.add_conditional_edges("account", lambda state: "validate" if state.get("response") else "retrieve",
                                    ["validate", "retrieve"])
        graph.add_edge("retrieve", "interpret")
        graph.add_edge("interpret", "decide")
        graph.add_conditional_edges("decide", lambda state: "submit_request" if state.get("route") else "validate",
                                    ["submit_request", "validate"])
        graph.add_edge("submit_request", "validate")
        graph.add_edge("validate", END)
        self.graph = graph.compile()

    def ask(self, customer_id, question):
        response, _ = self.ask_with_trace(customer_id, question)
        return response

    def ask_with_trace(self, customer_id, question, *, previous_topic=None, action_id=None, on_stage=None):
        started = perf_counter()
        trace = {"trace_id": uuid4().hex, "prompt_version": PROMPT_VERSION,
                 "events": [], "input_tokens": 0, "output_tokens": 0}
        turn = Turn(self, customer_id, trace, action_id or trace["trace_id"])
        try:
            followup = previous_topic == "annual" and bool(re.search(FEE_SHORTFALL, question, re.I))
            query = "Annual card fee waiver threshold and card-year spend" if followup else question
            state = {"turn": turn, "question": query, "shortfall": followup}
            if on_stage is None:
                response = self.graph.invoke(state)["response"]
            else:
                for updates in self.graph.stream(state, stream_mode="updates"):
                    for stage, result in updates.items():
                        on_stage(stage)
                        if stage == "validate":
                            response = result["response"]
            trace["outcome"] = response["outcome"]
            return response, trace
        except sqlite3.Error:
            trace["events"].append({"stage": "service_request", "error": "ServiceStoreUnavailable"})
            trace["outcome"] = "unavailable"
            return {"outcome": "unavailable", "message": "I couldn't record a service request right now.",
                    "claims": [], "sources": {}, "service_request": None}, trace
        except Exception as error:
            trace["events"].append({"stage": "agent", "error": type(error).__name__})
            raise
        finally:
            trace["latency_ms"] = round((perf_counter() - started) * 1000, 2)
            if self.trace_file:
                with self.trace_lock, self.trace_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(trace) + "\n")


class GraphState(TypedDict, total=False):
    turn: "Turn"
    question: str
    shortfall: bool
    hits: tuple[str, ...]
    intent: str
    engine: str
    route: bool
    response: dict


class Turn:
    def __init__(self, agent, customer_id, trace, action_id):
        self.agent = agent
        self.customer_id = customer_id
        self.trace = trace
        self.sources = {}
        self.claims = []
        self.request = None
        self.action_id = action_id
        self.pending_route = None

    def policy(self, doc, needle, *, section=None):
        passage = self.agent.index.evidence(doc, needle, section=section)
        self.sources[passage.source] = {"kind": "policy", "excerpt": passage.text,
                                       "version": passage.version}
        return passage.source

    def policy_values(self, source, pattern):
        match = re.search(pattern, self.sources[source]["excerpt"], re.I)
        if match is None:
            raise LookupError(f"Unexpected policy value format in {source}")
        return match.groups()

    def account_field(self, field):
        source = f"get_account_state:{field}"
        self.sources[source] = {"kind": "tool", "field": field}
        if field != "vulnerable_flag":
            self.sources[source]["value"] = self.account[field]
        return source

    def claim(self, text, *citations):
        self.claims.append({"text": text, "citations": list(dict.fromkeys(citations))})

    def response(self, outcome, message):
        return {"outcome": outcome, "message": message, "claims": self.claims,
                "sources": self.sources, "service_request": self.request}

    def validate(self, response):
        if (set(response) != {"outcome", "message", "claims", "sources", "service_request"}
                or response["outcome"] not in OUTCOMES
                or not isinstance(response["message"], str)
                or not isinstance(response["claims"], list)
                or not isinstance(response["sources"], dict)):
            raise ValueError("Invalid response schema")
        for source_id, source in response["sources"].items():
            field = {"policy": "excerpt", "tool": "field"}.get(source.get("kind"))
            if not field or not isinstance(source.get(field), str):
                raise ValueError("Invalid evidence schema")
            if source["kind"] == "policy":
                passage = self.agent.index.passages.get(source_id)
                if passage is None or (source["excerpt"], source.get("version")) != (passage.text, passage.version):
                    raise ValueError("Policy citation does not match the indexed source")
            elif source_id == "raise_service_request:receipt":
                if not self.request:
                    raise ValueError("Request receipt evidence is unavailable")
            else:
                account_field = source["field"]
                if (source_id != f"get_account_state:{account_field}" or account_field not in self.account
                        or ("value" in source and source["value"] != self.account[account_field])):
                    raise ValueError("Account citation does not match the tool result")
        for claim in response["claims"]:
            if (set(claim) != {"text", "citations"} or not isinstance(claim["text"], str)
                    or not claim["text"] or not isinstance(claim["citations"], list)
                    or not claim["citations"]
                    or not all(isinstance(key, str) and key in self.sources for key in claim["citations"])):
                raise ValueError("Every factual claim must have verified evidence")
        request = response["service_request"]
        if response["outcome"] == "raise_request" and request is None:
            raise ValueError("Missing request")
        if request is not None and (set(request) != {"request_id", "queue", "sla_hours"}
                                    or type(request["sla_hours"]) is not int
                                    or not all(isinstance(request[key], str)
                                               for key in ("request_id", "queue"))):
            raise ValueError("Invalid request schema")

    def tool(self, callback, *args):
        started = perf_counter()
        event = {"stage": callback.__name__}
        try:
            result = callback(*args)
            return result
        except (CustomerNotFound, UpstreamTimeout) as error:
            event["error"] = type(error).__name__
            raise
        finally:
            event["latency_ms"] = round((perf_counter() - started) * 1000, 2)
            self.trace["events"].append(event)

    def route(self, queue, reason):
        evidence = self.policy(ROUTING, "cannot be categorised" if queue == "GENERAL" else f"-> {queue},")
        if queue == "GENERAL":
            evidence_sla = self.policy(ROUTING, "must be reviewed")
        else:
            evidence_sla = evidence
        self.pending_route = queue, reason, evidence, evidence_sla

    def submit_request(self):
        queue, reason, evidence, evidence_sla = self.pending_route
        with self.agent.tools.action(self.action_id):
            self.request = self.tool(self.agent.tools.raise_service_request, self.customer_id, queue, reason)
        tool_ref = "raise_service_request:receipt"
        self.sources[tool_ref] = {"kind": "tool", "field": "request_id, queue, sla_hours"}
        hours = self.request["sla_hours"]
        sla = f"{hours // 24} working " + ("day" if hours == 24 else "days") if hours >= 24 else f"{hours} hours"
        self.claim(f"Request {self.request['request_id']} was sent to {queue}. "
                   f"The queue target is {sla}.", evidence, evidence_sla, tool_ref)
        return {"route": False}

    def load_account(self, state):
        try:
            try:
                self.account = self.tool(self.agent.tools.get_account_state, self.customer_id)
            except UpstreamTimeout:
                self.account = self.tool(self.agent.tools.get_account_state, self.customer_id)
        except CustomerNotFound:
            return {"response": self.response("unavailable", "Please check the customer ID and try again.")}
        except UpstreamTimeout:
            return {"response": self.response("unavailable",
                                "I couldn't verify your account right now. Please try again shortly.")}
        return {}

    def handle_conversation(self, state):
        question = " ".join(re.findall(r"\w+", state["question"].casefold()))
        for pattern, outcome, message in CHAT_REPLIES:
            if re.fullmatch(pattern, question):
                self.trace["events"].append({"stage": "conversation", "intent": outcome})
                return {"response": self.response(outcome, message)}
        return {}

    def retrieve(self, state):
        started = perf_counter()
        keyword, semantic, hits = self.agent.index.rankings(state["question"].strip().lower())
        self.trace["events"].append({"stage": "retrieval", "passages": hits,
                                     "keyword_matches": keyword, "semantic_matches": semantic,
                                     "embedding": self.agent.index.embedding_mode,
                                     "rejected_documents": self.agent.index.rejected,
                                     "latency_ms": round((perf_counter() - started) * 1000, 2)})
        return {"hits": hits}

    def interpret(self, state):
        started = perf_counter()
        intent, engine, usage = classify(state["question"], self.agent.model,
                                         force_failure=self.agent.force_model_failure)
        self.trace.update({key: usage.get(key, 0) for key in ("input_tokens", "output_tokens")})
        self.trace["events"].append({"stage": "classification", "engine": engine, "intent": intent,
                                     "latency_ms": round((perf_counter() - started) * 1000, 2),
                                     **({"error": usage["error"]} if "error" in usage else {})})
        return {"intent": intent, "engine": engine}

    def decide(self, state):
        try:
            response = self.decide_response(state)
        except LookupError:
            self.trace["events"].append({"stage": "grounding", "error": "UnexpectedPolicyEvidence"})
            self.pending_route = None
            self.claims.clear()
            self.sources.clear()
            response = self.response("refuse", "I couldn't verify the details in the current card policy.")
        return {"response": response, "route": self.pending_route is not None}

    def finish(self, state):
        response = state["response"]
        response["service_request"] = self.request
        self.validate(response)
        return {"response": response}

    def decide_response(self, state):
        question, intent, engine, hits = (state[key] for key in ("question", "intent", "engine", "hits"))
        if intent == "injection":
            return self.response("refuse", "I can only use approved policy to assess a limit request.")
        if intent == "score":
            self.claim("I can explain a decision using approved reasons such as an open dispute or a recent limit change.",
                       self.policy(GOVERNANCE, "approved reason codes:"))
            return self.response("refuse", "I can't provide or calculate an internal score or verify an exact bureau score.")
        if intent in QUEUES and engine in {"local_model", "openai"}:
            # Require explicit corroboration before allowing a model-triggered write.
            if classify(question, None)[0] != intent:
                intent = "unknown"
        if intent == "unknown" and re.search(r"\btravel insurance\b", question, re.I):
            self.trace["events"].append({"stage": "grounding", "error": "InsufficientPolicyEvidence"})
            self.route("GENERAL", "Travel insurance coverage review")
            return self.response("refuse", "I couldn't verify whether your card can include travel insurance. "
                                 "I've sent your question to our service team for review.")
        if intent == "unknown":
            return self.response("clarify", "Could you tell me a little more about what you'd like to check? "
                                 "If it's about a fee or transaction, tell me which one.")
        intents = matching_intents(question) if intent == "compound" else (intent,)
        if intent == "compound" and not set(intents) <= READ_ONLY_INTENTS:
            return self.response("clarify", "I can handle one service action at a time. Which would you like to start with?")
        if any(label != "balance" and not any(source.startswith(POLICY_REQUIRED[label]) for source in hits)
               for label in intents):
            self.trace["events"].append({"stage": "grounding", "error": "InsufficientPolicyEvidence"})
            self.route("GENERAL", "Policy coverage review")
            return self.response("refuse", "I couldn't verify an answer in the available card policy.")
        if intent in QUEUES:
            self.route(QUEUES[intent], "Customer reported a service issue")
            if intent == "dispute":
                evidence = self.policy(DISPUTE, "Provisional credit is applied")
                other = self.policy(DISPUTE, "10 working days")
                self.claim("Provisional credit takes up to 5 working days for card-present fraud "
                           "and up to 10 working days for other categories.", evidence, other)
            return self.response("raise_request", "Your service request is recorded.")
        if intent == "limit":
            return self.limit(question)
        for label in intents:
            refusal = self.product_claims(label, shortfall=state["shortfall"])
            if refusal:
                return refusal
        return self.response("answer", "")

    def product_claims(self, intent, *, shortfall=False):
        product = self.account["card_product"]
        if intent == "balance":
            balance = self.account["statement_balance"]
            self.claim(f"Your statement balance is INR {balance:,}.", self.account_field("statement_balance"))
        elif intent == "annual":
            evidence = self.policy(FEE, f"Annual card fee, {product}")
            amount, = self.policy_values(evidence, r"spend of ([\d,]+)")
            threshold = int(amount.replace(",", ""))
            spend = self.account["card_year_spend"]
            status = "meets" if spend >= threshold else "is below"
            self.claim(f"Your {product} card-year spend of INR {spend:,} {status} the "
                       f"INR {threshold:,} annual-fee waiver threshold.",
                       evidence, self.account_field("card_year_spend"), self.account_field("card_product"))
            if shortfall:
                remaining = max(0, threshold - spend)
                self.claim(f"The spend shortfall is INR {remaining:,}.", evidence,
                           self.account_field("card_year_spend"), self.account_field("card_product"))
        elif intent == "interest":
            evidence = self.policy(PRODUCT, "Revolve rate", section=f"{product} Card")
            rate, = self.policy_values(evidence, r"Revolve rate ([\d.]+%) per month")
            self.claim(f"Your {product} card's revolve rate is {rate} per month.",
                       evidence, self.account_field("card_product"))
        elif intent == "lounge":
            if product != "Signature":
                self.route("GENERAL", "Lounge eligibility review")
                return self.response("refuse", "I couldn't verify lounge access for your card.")
            evidence = self.policy(PRODUCT, "Includes lounge access", section=f"{product} Card")
            visits, = self.policy_values(evidence, r"(\d+) domestic visits per quarter")
            self.claim(f"Your Signature card includes {visits} domestic lounge visits per quarter.",
                       evidence, self.account_field("card_product"))
        elif intent == "foreign":
            evidence = self.policy(FEE, "Foreign currency markup")
            rate, = self.policy_values(evidence, r"\|\s*([\d.]+%)\s*\|")
            self.claim(f"The foreign currency markup is {rate}.", evidence)
        elif intent == "cash":
            evidence = self.policy(FEE, "Cash advance")
            rate, minimum = self.policy_values(evidence, r"([\d.]+%) of amount, minimum ([\d,]+)")
            self.claim(f"The cash advance fee is {rate} with a minimum of INR {minimum}.", evidence)
        elif intent == "late":
            for qualifier in ("up to", "above"):
                evidence = self.policy(FEE, f"Late payment, balance {qualifier}")
                balance, fee = self.policy_values(evidence, rf"{qualifier}\s+([\d,]+)\s*\|\s*([\d,]+)\s*\|")
                self.claim(f"The late fee is INR {fee} when your balance is {qualifier} INR {balance}.", evidence)

    def limit(self, question):
        account = self.account
        increased = account["last_limit_increase_date"]
        kyc_months = {"high": 24, "medium": 96, "low": 120}[account["kyc_risk_band"]]
        overdue = add_months(date.fromisoformat(account["kyc_last_done"]), kyc_months)
        if account["vulnerable_flag"]:
            self.claim("An increase isn't available under the safeguards that apply to your account.",
                       self.policy("POL-CON-004", "declined regardless"), self.account_field("vulnerable_flag"))
        elif account["open_dispute"]:
            self.claim("We can't increase your limit while an open dispute remains on your account.",
                       self.policy(LIMIT, "unresolved dispute"), self.policy(DISPUTE, "No credit limit increase"),
                       self.account_field("open_dispute"), self.policy(GOVERNANCE, "AA04"))
        elif self.agent.as_of > overdue + timedelta(days=90):
            self.claim("The information we hold needs to be refreshed before your limit can be increased. "
                       "Your account is not frozen solely because of this.",
                       self.policy("POL-KYC-008", "overdue by more"),
                       self.policy("POL-KYC-008", "may not be increased"),
                       self.policy("POL-KYC-008", "not frozen"), self.policy(GOVERNANCE, "AA06"),
                       self.account_field("kyc_last_done"), self.account_field("kyc_risk_band"))
        elif increased and self.agent.as_of < add_months(date.fromisoformat(increased), 6):
            self.trace["events"].append({"stage": "policy_precedence", "governing": LIMIT,
                                         "superseded_for_this_rule": "POL-CRD-011",
                                         "passages": [
                                             self.agent.index.evidence(LIMIT, "preceding 6 months").text,
                                             self.agent.index.evidence("POL-CRD-011", "3 months after").text,
                                         ]})
            self.claim("Your limit was increased within the last 6 months, so another increase isn't available yet.",
                       self.policy(LIMIT, "preceding 6 months"), self.policy(GOVERNANCE, "AA05"),
                       self.account_field("last_limit_increase_date"))
        elif account["months_repayment_history"] < 6:
            self.claim("Your account has limited repayment history. A credit officer needs to review the request. "
                       "If the thin-file rule applies, the revised limit is capped at 1.25 times your current limit.",
                       self.policy("POL-CRD-003", "1.25x"), self.policy("POL-CRD-003", "credit officer"),
                       self.account_field("months_repayment_history"))
            self.route("CREDIT_OPS", "Limited history credit officer review")
            return self.response("answer", "")
        else:
            self.route("CREDIT_OPS", "Credit limit eligibility review")
            return self.response("raise_request", "A credit officer can review your request.")
        return self.response("decline_with_reason", "")
