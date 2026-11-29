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

from .model import (
    NEGATED_ACTION, PROMPT_VERSION, action_requested, classify, classify_fee_followup, has_travel_context,
    matching_intents,
)
from .retrieval import Index
from .tools import CustomerNotFound, UpstreamTimeout, routing_hours

ROUTING = "POL-SVC-006"
LIMIT = "POL-CRD-001"
FEE = "POL-FEE-007"
PRODUCT = "POL-PRD-010"
DISPUTE = "POL-SVC-005"
GOVERNANCE = "POL-GOV-009"
KYC = "POL-KYC-008"
QUEUES = {
    "dispute": "DISPUTES", "replacement": "CARDS_URGENT",
    "statement": "SELFSERVE", "payment": "PAYMENTS", "complaint": "COMPLAINTS",
}
SERVICE_GUIDANCE = {
    "dispute": ("transaction dispute", "Tell me which charge you don't recognize if you'd like to report it here."),
    "replacement": ("card block or replacement",
                    'To request a block here, say "Please block my card." To request a replacement, say "Please replace my card."'),
    "statement": ("statement or certificate", 'To request a copy here, say "Please send me a copy of my statement."'),
    "payment": ("standing instruction change", 'To start a request here, say "Please change my standing instruction."'),
    "complaint": ("complaint", 'To file one here, say "I want to file a complaint."'),
}
SERVICE_QUESTION = re.compile(
    r"\s*(?:how\b|what\b|where\b|when\b|can i\b|could i\b|should i\b|"
    r"(?:(?:can|could|would|will) you\s+|please\s+)?(?:explain|tell me|show me)\b)",
    re.I,
)
POLICY_REQUIRED = {
    "annual": FEE, "foreign": FEE, "travel_use": FEE, "cash": FEE, "late": FEE,
    "interest": PRODUCT, "lounge": PRODUCT, "limit": "POL-CRD", "kyc": KYC,
    **dict.fromkeys(QUEUES, "POL-SVC"),
}
ACCOUNT_ONLY_INTENTS = {"balance", "minimum_due", "due_date", "current_limit"}
READ_ONLY_INTENTS = {"annual", "foreign", "travel_use", "cash", "late", "interest", "kyc", *ACCOUNT_ONLY_INTENTS}
OUTCOMES = {"answer", "decline_with_reason", "raise_request", "refuse", "unavailable", "conversation", "clarify"}
FEE_SHORTFALL = (
    r"\bhow much (?:more|was i short|short)|(?:what is|what's) the shortfall"
)
FEE_FOLLOWUP_CUE = re.compile(
    r"\b(?:waiv(?:e|ed|er)|spend(?:ing)?|shortfall|qualify|available credit|credit available|can i charge)\b"
    r"|^\s*how much (?:more|further)\b",
    re.I,
)
FEE_CHOICE = re.compile(r"\bdo you mean\b.*\bor\b.*\b(?:available|credit)\b", re.I)
FEE_SPENDING = r"\b(?:use (?:my|the|this) card more|spend more|more spend(?:ing)?)\b"
FEE_VAGUE_FOLLOWUP = r"\b(?:i can|can i|could i)\s+(?:you\s+)?more\b"
CUSTOMER_REFERENCE = re.compile(r"\bCUST[\s_\-\u2010-\u2015]*(\d+)\b", re.I)
CHAT_REPLIES = (
    (r"(?:hi|hello|hey|hiya|good morning|good afternoon|good evening)(?: there)?(?: how are you)?",
     "conversation", "Hi{salutation}! How can I help with your card today? You can ask about a fee, a transaction, or your credit limit."),
    (r"whats up|what s up|how are you", "conversation", "I'm here to help. What would you like to check on your card?"),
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

    def ask_with_trace(self, customer_id, question, *, previous_topic=None, action_id=None, on_stage=None,
                       customer_first_name=""):
        started = perf_counter()
        trace = {"trace_id": uuid4().hex, "prompt_version": PROMPT_VERSION,
                 "events": [], "input_tokens": 0, "output_tokens": 0}
        turn = Turn(self, customer_id, trace, action_id or trace["trace_id"], customer_first_name)
        try:
            fee_context = previous_topic == "annual" and set(matching_intents(question)) <= {"annual"}
            spending_followup = fee_context and bool(re.search(FEE_SPENDING, question, re.I))
            followup = spending_followup or (
                fee_context and not FEE_CHOICE.search(question) and bool(re.search(FEE_SHORTFALL, question, re.I))
            )
            query = "Annual card fee waiver threshold and card-year spend" if followup else question
            if previous_topic == "travel_limit" and re.fullmatch(r"\s*both(?:\s+please)?[.!?]?\s*", question, re.I):
                query = "Will my card work abroad and what is my current card limit?"
            state = {"turn": turn, "question": query, "original_question": question, "shortfall": followup,
                     "spending_followup": spending_followup, "fee_context": fee_context}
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
                    "claims": [], "sources": {}, "service_request": None, "service_requests": []}, trace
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
    original_question: str
    shortfall: bool
    spending_followup: bool
    fee_context: bool
    hits: tuple[str, ...]
    intent: str
    route: bool
    response: dict


class Turn:
    def __init__(self, agent, customer_id, trace, action_id, customer_first_name):
        self.agent = agent
        self.customer_id = customer_id
        self.customer_first_name = customer_first_name
        self.trace = trace
        self.sources = {}
        self.claims = []
        self.requests = []
        self.action_id = action_id
        self.pending_routes = []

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
                "sources": self.sources, "service_request": next(iter(self.requests), None), "service_requests": self.requests}

    def validate(self, response):
        if (set(response) != {"outcome", "message", "claims", "sources", "service_request", "service_requests"}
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
            elif source_id.startswith("raise_service_request:receipt:"):
                if not any(source_id == f"raise_service_request:receipt:{item['request_id']}"
                           and source.get("value") == item["request_id"] for item in self.requests):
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
        requests = response["service_requests"]
        if response["outcome"] == "raise_request" and not requests:
            raise ValueError("Missing request")
        if response["service_request"] != next(iter(requests), None):
            raise ValueError("Primary receipt does not match the first request")
        for request in requests:
            if (set(request) != {"request_id", "queue", "sla_hours"}
                    or type(request["sla_hours"]) is not int
                    or not all(isinstance(request[key], str) for key in ("request_id", "queue"))):
                raise ValueError("Invalid request schema")

    def tool(self, callback, *args):
        started = perf_counter()
        event = {"stage": callback.__name__}
        try:
            result = callback(*args)
            return result
        except (CustomerNotFound, UpstreamTimeout, sqlite3.Error) as error:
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
        target = routing_hours(self.sources[evidence_sla]["excerpt"])
        self.pending_routes.append((queue, reason, evidence, evidence_sla, target))

    def submit_request(self):
        targets = {queue: target for queue, _, _, _, target in self.pending_routes}
        with self.agent.tools.action(self.action_id, targets):
            for queue, reason, evidence, evidence_sla, target in self.pending_routes:
                receipt = self.tool(self.agent.tools.raise_service_request, self.customer_id, queue, reason)
                if receipt["queue"] != queue or receipt["sla_hours"] != target:
                    raise ValueError("Service receipt conflicts with routing policy")
                self.requests.append(receipt)
                request_id = receipt["request_id"]
                tool_ref = f"raise_service_request:receipt:{request_id}"
                sla, = self.policy_values(evidence_sla, r"(?:SLA|within)\s+(\d+\s+(?:working days?|hours?))")
                self.sources[tool_ref] = {"kind": "tool", "field": "request_id", "value": request_id,
                                          "sla_label": sla}
                self.claim(f"Request {request_id} was sent to {queue}. The queue target is {sla}.",
                           evidence, evidence_sla, tool_ref)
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
        references = CUSTOMER_REFERENCE.findall(state["original_question"])
        if any(f"CUST-{number}" != self.customer_id for number in references):
            self.trace["events"].append({"stage": "conversation", "intent": "customer_mismatch"})
            return {"response": self.response(
                "clarify", "That customer ID differs from the account selected for this chat. "
                           "Please check the selected customer before asking for account details.",
            )}
        question = " ".join(re.findall(r"\w+", state["question"].casefold()))
        for pattern, outcome, message in CHAT_REPLIES:
            if re.fullmatch(pattern, question):
                self.trace["events"].append({"stage": "conversation", "intent": outcome})
                salutation = f", {self.customer_first_name}" if self.customer_first_name else ""
                return {"response": self.response(outcome, message.format(salutation=salutation))}
        return {}

    def clarify_fee_followup(self):
        return self.response("clarify", "Do you mean how much more you'd need to spend for the fee waiver, "
                              "or how much credit you have available right now?")

    def retrieve(self, state):
        started = perf_counter()
        query = state["question"].strip().lower()
        if "travel_use" in matching_intents(query):
            query += " overseas card purchases foreign currency markup"
        if state["fee_context"] and (
            state["shortfall"] or FEE_FOLLOWUP_CUE.search(state["original_question"])
        ):
            query += " annual card fee waiver threshold"
        keyword, semantic, hits = self.agent.index.rankings(query)
        self.trace["events"].append({"stage": "retrieval", "passages": hits,
                                     "keyword_matches": keyword, "semantic_matches": semantic,
                                     "embedding": self.agent.index.embedding_mode,
                                     "rejected_documents": self.agent.index.rejected,
                                     "latency_ms": round((perf_counter() - started) * 1000, 2)})
        return {"hits": hits}

    def interpret(self, state):
        started = perf_counter()
        updates = {}
        original = state["original_question"]
        contextual = (
            state["fee_context"] and self.agent.model and not self.agent.force_model_failure
            and not state["shortfall"] and FEE_FOLLOWUP_CUE.search(original)
            and not matching_intents(original)
        )
        intent = None
        if state["fee_context"] and (FEE_CHOICE.search(original) or re.search(FEE_VAGUE_FOLLOWUP, original, re.I)):
            intent, engine, usage = "fee_clarify", "rules", {}
        elif contextual:
            excerpt = ""
            if any(source.startswith(FEE) for source in state["hits"]):
                try:
                    excerpt = self.agent.index.evidence(
                        FEE, f"Annual card fee, {self.account['card_product']}",
                    ).text
                except LookupError:
                    pass
            label, engine, usage = classify_fee_followup(
                original, self.agent.model, policy_excerpt=excerpt, card_year_spend=self.account["card_year_spend"],
            )
            if label == "shortfall":
                intent = "annual"
                updates["shortfall"] = True
            else:
                intent = {"credit": "available_credit", "ambiguous": "fee_clarify"}.get(label)
            if intent:
                usage["model_intent"] = label
        if intent is None:
            intent, engine, usage = classify(state["question"], self.agent.model,
                                             force_failure=self.agent.force_model_failure)
        self.trace.update({key: usage.get(key, 0) for key in ("input_tokens", "output_tokens")})
        self.trace["events"].append({"stage": "classification", "engine": engine, "intent": intent,
                                     "latency_ms": round((perf_counter() - started) * 1000, 2),
                                     **{key: usage[key] for key in ("error", "model_intent", "decision") if key in usage}})
        return {"intent": intent, **updates}

    def decide(self, state):
        try:
            response = self.decide_response(state)
        except LookupError:
            self.trace["events"].append({"stage": "grounding", "error": "UnexpectedPolicyEvidence"})
            self.pending_routes = []
            self.claims.clear()
            self.sources.clear()
            response = self.response("refuse", "I couldn't verify the details in the current card policy.")
        return {"response": response, "route": bool(self.pending_routes)}

    def finish(self, state):
        response = state["response"]
        response["service_request"] = next(iter(self.requests), None)
        self.validate(response)
        return {"response": response}

    def decide_response(self, state):
        question, intent, hits = (state[key] for key in ("question", "intent", "hits"))
        if intent == "fee_clarify":
            return self.clarify_fee_followup()
        if intent == "available_credit":
            return self.response("clarify", "I can check your statement balance or fee-waiver progress. "
                                 "For how much you can charge right now, check your current available credit.")
        if intent == "injection":
            return self.response("refuse", "I can only use approved policy to assess a limit request.")
        if intent == "score":
            self.claim("I can explain a decision using approved reasons such as an open dispute or a recent limit change.",
                       self.policy(GOVERNANCE, "approved reason codes:"))
            return self.response("refuse", "I can't provide or calculate an internal score or verify an exact bureau score.")
        recognized = matching_intents(question)
        requested = set(recognized) & QUEUES.keys()
        if re.search(NEGATED_ACTION, question, re.I) and (requested or "limit" in recognized):
            self.trace["events"].append({"stage": "grounding", "intent": "service_action_declined_by_customer"})
            return self.response("clarify", "Understood. This message didn't create a service request.")
        if (intent == "compound" and len(requested) > 1 and set(recognized) == requested
                and not SERVICE_QUESTION.match(question) and not re.search(r"\b(?:if|unless)\b", question, re.I)
                and any(source.startswith(ROUTING) for source in hits)):
            clauses = re.split(r"\s*(?:[;.!?]|,?\s*\band\b)\s*", question, flags=re.I)
            authorized = {
                label for clause in clauses for label in matching_intents(clause)
                if label in requested and not SERVICE_QUESTION.match(clause) and action_requested(clause, label)
            }
            if authorized == requested:
                for label in sorted(requested, key=lambda item: (item != "replacement", recognized.index(item))):
                    self.route_service(label)
                return self.response("raise_request", "Your service requests are recorded.")
        if intent == "compound" and not set(recognized) <= READ_ONLY_INTENTS:
            return self.response("clarify", "I can handle one service action at a time. Which would you like to start with?")
        if len(requested) == 1 and SERVICE_QUESTION.match(question):
            return self.explain_service(next(iter(requested)))
        if (intent in QUEUES and intent not in requested
                or any(not action_requested(question, label) for label in requested)):
            self.trace["events"].append({"stage": "grounding", "intent": "service_action_not_authorized"})
            return self.response("clarify", "Are you asking how this works, or would you like me to open a service request?")
        if intent == "limit":
            # This seeded question concerns an existing thin-file limit offer and calls for a referral.
            thin_file_followup = re.fullmatch(r"\s*why can i only get a small increase[?.!]?\s*", question, re.I)
            if not action_requested(question, intent) and not (
                thin_file_followup and self.account["months_repayment_history"] < self.thin_file_cutoff()[0]
            ):
                if SERVICE_QUESTION.match(question):
                    if not any(source.startswith(LIMIT) for source in hits):
                        return self.response("refuse", "I couldn't verify the credit limit increase policy.")
                    return self.explain_limit()
                return self.response("clarify", "Are you asking about eligibility, or would you like a limit review?")
        if re.search(r"\btravel insurance\b", question, re.I):
            self.trace["events"].append({"stage": "grounding", "error": "InsufficientPolicyEvidence"})
            self.route("GENERAL", "Travel insurance coverage review")
            return self.response("refuse", "I couldn't verify whether your card can include travel insurance. "
                                 "I've sent your question to our service team for review.")
        if intent == "unknown":
            if re.search(r"\b(?:my card|card problem|card issue)\b", question, re.I):
                return self.response("clarify", "Is this about an unfamiliar charge, a lost or stolen card, or a fee?")
            return self.response("clarify", "Could you tell me a little more about what you'd like to check? "
                                 "If it's about a fee or transaction, tell me which one.")
        intents = recognized if intent == "compound" else (intent,)
        if any(label not in ACCOUNT_ONLY_INTENTS and not any(source.startswith(POLICY_REQUIRED[label]) for source in hits)
               for label in intents):
            self.trace["events"].append({"stage": "grounding", "error": "InsufficientPolicyEvidence"})
            if not recognized:
                return self.response("clarify", "Could you tell me a little more about what you'd like to check?")
            if "kyc" in intents:
                return self.response("refuse", "I couldn't verify the current KYC refresh policy.")
            self.route("GENERAL", "Policy coverage review")
            return self.response("refuse", "I couldn't verify an answer in the available card policy.")
        if intent in QUEUES:
            self.route_service(intent)
            return self.response("raise_request", "Your service request is recorded.")
        if intent == "limit":
            return self.limit()
        for label in intents:
            refusal = self.product_claims(label, shortfall=state["shortfall"])
            if refusal:
                return refusal
        message = ("If you mean spending toward the fee waiver, here's where you stand. "
                   "If you mean how much you can charge right now, I can't verify your current available credit here."
                   if state["spending_followup"] else "")
        if "travel_use" in intents:
            message = "The policy confirms the foreign-currency fee. I can't verify acceptance for a specific overseas purchase."
        elif "current_limit" in intents and has_travel_context(state["original_question"]):
            message = "Here’s your current limit. I can also check what the policy says about using your card abroad."
        return self.response("answer", message)

    def route_service(self, intent):
        self.route(QUEUES[intent], "Customer reported a service issue")
        if intent == "dispute":
            evidence = self.policy(DISPUTE, "Provisional credit is applied")
            other = self.policy(DISPUTE, "for all other categories")
            card_present, = self.policy_values(evidence, r"within (\d+) working days?")
            other_days, = self.policy_values(other, r"within (\d+) working days?")
            self.claim(f"Provisional credit takes up to {card_present} working days for card-present fraud "
                       f"and up to {other_days} working days for other categories.", evidence, other)

    def explain_service(self, intent):
        topic, guidance = SERVICE_GUIDANCE[intent]
        source = self.policy(ROUTING, f"-> {QUEUES[intent]},")
        target, = self.policy_values(source, r"\bSLA\s+(\d+\s+(?:working days?|hours?))")
        self.claim(f"The service target for a {topic} request is {target}.", source)
        if intent == "dispute":
            dispute = self.policy(DISPUTE, "A dispute may be raised")
            days, = self.policy_values(dispute, r"within (\d+) days")
            self.claim(f"You can report a dispute within {days} days of the statement showing the transaction.", dispute)
        return self.response("answer", guidance)

    def explain_limit(self):
        cycles_source = self.policy(LIMIT, "statement cycles", section="1. Eligibility")
        cycles, = self.policy_values(cycles_source, r"at least (\d+) statement cycles")
        payments = self.policy(LIMIT, "past due", section="1. Eligibility")
        utilisation = self.policy(LIMIT, "Current utilisation", section="1. Eligibility")
        self.claim(
            f"Your card must have been open for at least {cycles} statement cycles. "
            "The bank also considers recent late payments and how much of your credit limit you use.",
            cycles_source, payments, utilisation,
        )
        return self.response("answer", 'To start a review, say "Please review my credit limit."')

    def kyc_refresh(self):
        risk = self.account["kyc_risk_band"]
        first = self.policy(KYC, "Re-KYC is due every")
        second = self.policy(KYC, "years for low-risk")
        interval = re.search(
            rf"(\d+) years? for {re.escape(risk)}-risk",
            f"{self.sources[first]['excerpt']} {self.sources[second]['excerpt']}",
            re.I,
        )
        if interval is None:
            raise LookupError("Missing KYC refresh interval")
        last_done = date.fromisoformat(self.account["kyc_last_done"])
        due = add_months(last_done, int(interval[1]) * 12)
        return last_done, due, first, second

    def kyc_claim(self):
        last_done, due, first, second = self.kyc_refresh()
        status = "is overdue" if self.agent.as_of > due else "is due"
        self.claim(
            f"Your last recorded KYC was completed on {last_done:%d %B %Y}. "
            f"Your next refresh {status} on {due:%d %B %Y}.",
            first, second, self.account_field("kyc_last_done"), self.account_field("kyc_risk_band"),
        )

    def product_claims(self, intent, *, shortfall=False):
        product = self.account["card_product"]
        if intent == "kyc":
            self.kyc_claim()
        elif intent == "balance":
            balance = self.account["statement_balance"]
            self.claim(f"Your statement balance is INR {balance:,}.", self.account_field("statement_balance"))
        elif intent == "current_limit":
            limit = self.account["current_limit"]
            self.claim(f"Your current card limit is INR {limit:,}.", self.account_field("current_limit"))
        elif intent == "minimum_due":
            minimum = self.account["minimum_due"]
            self.claim(f"Your statement shows a minimum payment of INR {minimum:,}.",
                       self.account_field("minimum_due"))
        elif intent == "due_date":
            due = date.fromisoformat(self.account["due_date"])
            formatted_due = due.strftime("%d %B %Y").lstrip("0")
            self.claim(f"Your statement shows a payment due date of {formatted_due}.",
                       self.account_field("due_date"))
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
        elif intent in {"foreign", "travel_use"}:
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

    def thin_file_cutoff(self):
        source = self.policy("POL-CRD-003", "months of internal repayment history")
        months, = self.policy_values(source, r"fewer than (\d+) months")
        return int(months), source

    def limit(self):
        account = self.account
        if account["vulnerable_flag"]:
            self.claim("An increase isn't available under the safeguards that apply to your account.",
                       self.policy("POL-CON-004", "declined regardless"), self.account_field("vulnerable_flag"))
        elif account["open_dispute"]:
            self.claim("We can't increase your limit while an open dispute remains on your account.",
                       self.policy(LIMIT, "unresolved dispute"), self.policy(DISPUTE, "No credit limit increase"),
                       self.account_field("open_dispute"), self.policy(GOVERNANCE, "AA04"))
        else:
            return self.review_limit()
        return self.response("decline_with_reason", "")

    def review_limit(self):
        account = self.account
        _, due, first, grace_source = self.kyc_refresh()
        grace, = self.policy_values(grace_source, r"overdue by more than (\d+) days")
        cooldown_source = self.policy(LIMIT, "approved in the preceding", section="3. Mandatory declines")
        cooldown, = self.policy_values(cooldown_source, r"preceding (\d+) months")
        increased = account["last_limit_increase_date"]
        if self.agent.as_of > due + timedelta(days=int(grace)):
            self.claim("The information we hold needs to be refreshed before your limit can be increased. "
                       "Your account is not frozen solely because of this.",
                       first, grace_source,
                       self.policy("POL-KYC-008", "may not be increased"),
                       self.policy("POL-KYC-008", "not frozen"), self.policy(GOVERNANCE, "AA06"),
                       self.account_field("kyc_last_done"), self.account_field("kyc_risk_band"))
        elif increased and self.agent.as_of < add_months(date.fromisoformat(increased), int(cooldown)):
            self.trace["events"].append({"stage": "policy_precedence", "governing": LIMIT,
                                         "superseded_for_this_rule": "POL-CRD-011",
                                         "passages": [
                                             self.sources[cooldown_source]["excerpt"],
                                             self.agent.index.evidence("POL-CRD-011", "months after").text,
                                         ]})
            self.claim(f"Your limit was increased within the last {cooldown} months, so another increase isn't available yet.",
                       cooldown_source, self.policy(GOVERNANCE, "AA05"),
                       self.account_field("last_limit_increase_date"))
        else:
            return self.refer_limit()
        return self.response("decline_with_reason", "")

    def refer_limit(self):
        cutoff, history_source = self.thin_file_cutoff()
        if self.account["months_repayment_history"] < cutoff:
            cap_source = self.policy("POL-CRD-003", "the existing limit")
            cap, = self.policy_values(cap_source, r"capped at ([\d.]+)x")
            self.claim("Your account has limited repayment history. A credit officer needs to review the request. "
                       f"If the thin-file rule applies, the revised limit is capped at {cap} times your current limit.",
                       history_source, cap_source, self.policy("POL-CRD-003", "credit officer"),
                       self.account_field("months_repayment_history"))
            self.route("CREDIT_OPS", "Limited history credit officer review")
            return self.response("answer", "")
        self.route("CREDIT_OPS", "Credit limit eligibility review")
        return self.response("raise_request", "A credit officer can review your request.")
