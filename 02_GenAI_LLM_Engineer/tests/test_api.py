import json
import os
import sqlite3
from dataclasses import replace
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import chromadb
from fastapi.testclient import TestClient

from banking.api import DemoRuntime, create_app
from banking.model import GEMINI_ENDPOINT, call_label_model, classify_fee_followup, configured_model, reconcile_intent


class ApiTest(unittest.TestCase):
    def test_gemini_uses_project_key_and_reports_tokens(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("GEMINI_API_KEY=test-key\n", encoding="utf-8")
            with (
                patch("banking.model.PROJECT_ENV", env_file),
                patch.dict(os.environ, {"BANKING_MODEL": "", "GEMINI_API_KEY": ""}),
                patch("openai.OpenAI") as openai,
            ):
                self.assertEqual(configured_model(), "gemini:gemini-3.8-flash")
                complete = openai.return_value.__enter__.return_value.chat.completions.create
                complete.return_value = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="foreign"))],
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=2),
                )
                self.assertEqual(call_label_model("Classify the question.", configured_model()), (
                    "foreign", "gemini", {"input_tokens": 100, "output_tokens": 2},
                ))
                self.assertEqual(openai.call_args.kwargs["base_url"], GEMINI_ENDPOINT)
                self.assertEqual(openai.call_args.kwargs["api_key"], "test-key")
                self.assertEqual(complete.call_args.kwargs["model"], "gemini-3.8-flash")

    def test_gemini_fee_followup_keeps_tool_returned_account_data_local(self):
        with patch("banking.model.call_label_model", return_value=("shortfall", "gemini", {})) as call:
            classify_fee_followup("How much further?", "gemini:gemini-3.8-flash",
                                  policy_excerpt="Waived at 400,000.", card_year_spend=162000)
            prompt = call.call_args.args[0]
            self.assertIn("previous topic", prompt)
            self.assertNotIn("162000", prompt)
            self.assertNotIn("Waived at 400,000", prompt)

    def test_model_intent_preserves_clear_requests_and_limits_ambiguous_actions(self):
        usage = {"input_tokens": 100, "output_tokens": 2}
        topic, trace = reconcile_intent("unknown", ("balance",), usage)
        self.assertEqual(topic, "balance")
        self.assertEqual(trace["model_intent"], "unknown")
        self.assertEqual(trace["input_tokens"], 100)
        self.assertEqual(reconcile_intent("replacement", (), usage)[0], "unknown")
        self.assertEqual(reconcile_intent("foreign", (), usage), ("foreign", usage))

    def test_service_writes_require_a_request_or_report(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            agent = runtime.agent("normal")
            questions = (
                "Do not block my card.", "Don't replace my card.", "I don't want to dispute a transaction.",
                "Can you block my card if it is actually lost?",
            )
            for question in questions:
                with self.subTest(question=question):
                    response = agent.ask("CUST-2000", question)
                    self.assertEqual(response["outcome"], "clarify")
                    self.assertIsNone(response["service_request"])
            for question, guidance in (
                ("How do I block my card?", "Please block my card"),
                ("How do I file a complaint?", "I want to file a complaint"),
                ("What happens if I dispute a transaction?", "charge you don't recognize"),
                ("What does unauthorized transaction mean?", "charge you don't recognize"),
                ("Please explain how to block my card.", "Please block my card"),
                ("Can you explain how to file a complaint?", "I want to file a complaint"),
            ):
                with self.subTest(question=question):
                    response = agent.ask("CUST-2000", question)
                    self.assertEqual(response["outcome"], "answer")
                    self.assertIn(guidance, response["message"])
                    self.assertTrue(any(source.startswith("POL-SVC-006:") for source in response["sources"]))
                    self.assertIsNone(response["service_request"])
            limit_info = agent.ask("CUST-2000", "How do I increase my credit limit?")
            self.assertEqual(limit_info["outcome"], "answer")
            self.assertIsNone(limit_info["service_request"])
            vague = agent.ask("CUST-2000", "Something's wrong with my card.")
            self.assertEqual(vague["outcome"], "clarify")
            self.assertIn("unfamiliar charge", vague["message"])
            with closing(sqlite3.connect(runtime.directory / "requests.sqlite")) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 0)
            for question, queue in (
                ("Please block my card.", "CARDS_URGENT"),
                ("I don't recognize a charge on my card.", "DISPUTES"),
                ("My wallet was stolen and the card was inside.", "CARDS_URGENT"),
                ("My wallet was stolen with my card inside.", "CARDS_URGENT"),
                ("A charge I never made appeared on my card.", "DISPUTES"),
            ):
                with self.subTest(question=question):
                    response = agent.ask("CUST-2000", question)
                    self.assertEqual(response["outcome"], "raise_request")
                    self.assertEqual(response["service_request"]["queue"], queue)

    def test_customer_mismatch_stops_before_account_lookup(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            agent = runtime.agent("timeout")
            for question in (
                "Can I see the statement balance for CUST-2001?",
                "How much was I short for cust 2001?",
                "Can you block the card for CUST_2001?",
                "What is the statement balance for CUST‑2001?",
            ):
                with self.subTest(question=question):
                    response, trace = agent.ask_with_trace("CUST-2000", question, previous_topic="annual")
                    self.assertEqual(response["outcome"], "clarify")
                    self.assertIn("customer ID differs", response["message"])
                    self.assertEqual(response["sources"], {})
                    self.assertIsNone(response["service_request"])
                    self.assertEqual(trace["events"], [{"stage": "conversation", "intent": "customer_mismatch"}])

    def test_chat_contract_and_idempotent_retry(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            client = TestClient(create_app(runtime=runtime, static_dir=None))
            config = client.get("/api/demo").json()
            self.assertEqual(config["customers"][0],
                             {"id": "CUST-2000", "product": "Signature", "first_name": "Priya"})
            other_customer = config["customers"][1]

            def ask(question, **options):
                payload = {"question": question, "customer_id": "CUST-2000", **options}
                result = client.post("/api/chat", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                return result.json()

            greeting = ask("hello", fault="timeout")
            self.assertTrue(greeting["response"]["message"].startswith("Hi, Priya! How can I help"))
            self.assertEqual([event["stage"] for event in greeting["trace"]["events"]], ["conversation"])
            self.assertIsNone(greeting["response"]["service_request"])
            switched_greeting = ask("hello", customer_id=other_customer["id"])
            self.assertTrue(switched_greeting["response"]["message"].startswith(
                f"Hi, {other_customer['first_name']}! How can I help",
            ))

            fee = ask("Was my annual fee waived?")
            self.assertEqual(fee["topic"], "annual")
            shortfall = ask("How much was I short?", previous_topic=fee["topic"])
            self.assertIn("238,000", shortfall["response"]["claims"][-1]["text"])
            self.assertTrue(shortfall["response"]["sources"])
            travel_thread = str(uuid4())
            limit = ask("I am going to sigapore i want to what is my card limit", conversation_id=travel_thread)
            self.assertEqual(limit["topic"], "travel_limit")
            self.assertIn("120,000", limit["response"]["claims"][0]["text"])
            self.assertIsNone(limit["response"]["service_request"])
            for question in (
                "both", "as i am travelling to sigapore, I want to know my card will work there and its limit",
            ):
                travel = ask(question, conversation_id=travel_thread)
                self.assertEqual(travel["response"]["outcome"], "answer")
                self.assertIn("can't verify acceptance", travel["response"]["message"])
                self.assertIn("120,000", " ".join(c["text"] for c in travel["response"]["claims"]))
                self.assertIn("3.5%", " ".join(c["text"] for c in travel["response"]["claims"]))
                self.assertIsNone(travel["response"]["service_request"])
            self.assertEqual(ask("limit")["response"]["outcome"], "answer")
            self.assertIn("120,000", ask("What is my current credit limit?")["response"]["claims"][0]["text"])
            review = ask("limit review")["response"]
            self.assertEqual(review["service_request"]["queue"], "CREDIT_OPS")
            thread = str(uuid4())
            ask("Was my annual fee waived?", conversation_id=thread)
            vague = ask("so i can you more right", conversation_id=thread)
            self.assertEqual(vague["response"]["outcome"], "clarify")
            self.assertEqual(vague["topic"], "annual")
            self.assertIn("credit you have available", vague["response"]["message"])
            self.assertIsNone(vague["response"]["service_request"])
            for question in ("me i can use my card more",
                             "i have spend only 162000 only that means i can use my card more"):
                followup = ask(question, conversation_id=thread)
                self.assertIn("238,000", followup["response"]["claims"][-1]["text"])
                self.assertIn("can't verify your current available credit", followup["response"]["message"])
                self.assertIsNone(followup["response"]["service_request"])
            with (
                patch.object(runtime.agent("normal"), "model", "openai:demo"),
                patch("banking.agent.classify_fee_followup", return_value=(
                    "shortfall", "local_model", {"input_tokens": 80, "output_tokens": 2},
                )) as contextual_model,
            ):
                question = "How much further to qualify for the waiver?"
                followup = ask(question, conversation_id=thread)
                self.assertIn("238,000", followup["response"]["claims"][-1]["text"])
                self.assertEqual(followup["trace"]["input_tokens"], 80)
                self.assertEqual(contextual_model.call_args.args[0], question)
                self.assertIn("4,00,000", contextual_model.call_args.kwargs["policy_excerpt"])
                self.assertEqual(contextual_model.call_args.kwargs["card_year_spend"], 162000)
            with patch("banking.agent.classify", return_value=("foreign", "local_model", {})):
                guess = ask("so what about more then", fault="retrieval_miss")
            self.assertEqual(guess["response"]["outcome"], "clarify")
            self.assertIsNone(guess["response"]["service_request"])
            replay = str(uuid4())
            ask("Was my annual fee waived?", conversation_id=replay)
            choice = ask(
                "Do you mean how much more you?d need to spend for the waiver, "
                "or how much credit you have available today?",
                conversation_id=replay,
            )
            self.assertEqual(choice["response"]["outcome"], "clarify")
            self.assertEqual(choice["topic"], "annual")
            shortfall = ask("How much more you'd need to spend for the fee waiver", conversation_id=replay)
            self.assertIn("238,000", shortfall["response"]["claims"][-1]["text"])
            with patch.object(runtime.agent("normal"), "model", "openai:demo"), patch(
                "banking.agent.classify_fee_followup", return_value=("ambiguous", "local_model", {}),
            ) as fee_model, patch("banking.model.call_label_model", return_value=("unknown", "local_model", {})):
                fx = ask("what will be FX chages", conversation_id=replay)
                self.assertIn("3.5%", fx["response"]["claims"][0]["text"])
                self.assertIsNone(fx["topic"])
                ask("Was my annual fee waived?", conversation_id=replay)
                limit = ask("how can i increase my card limit", conversation_id=replay)
                self.assertIn("statement cycles", limit["response"]["claims"][0]["text"])
                self.assertIsNone(limit["response"]["service_request"])
                self.assertIsNone(limit["topic"])
                ask("Was my annual fee waived?", conversation_id=replay)
                kyc = ask("Is my KYC done", conversation_id=replay)
                self.assertIn("get_account_state:kyc_last_done", kyc["response"]["sources"])
                self.assertTrue(any(key.startswith("POL-KYC-008") for key in kyc["response"]["sources"]))
                self.assertIsNone(kyc["response"]["service_request"])
                self.assertIsNone(kyc["topic"])
                fee_model.assert_not_called()
                ask("Was my annual fee waived?", conversation_id=replay)
                other = ask("fee and transaction both", conversation_id=replay)
                self.assertEqual(other["response"]["outcome"], "clarify")
                self.assertIsNone(other["topic"])
                fee_model.assert_not_called()
            timeout = ask("Was my annual fee waived?", fault="timeout")
            self.assertEqual(timeout["response"]["outcome"], "unavailable")

            dispute = config["scenarios"][1]
            action_id = str(uuid4())
            original = ask(dispute["question"], customer_id=dispute["customer_id"], action_id=action_id)
            retry = ask(dispute["question"], customer_id=dispute["customer_id"], action_id=action_id)
            self.assertEqual(original["response"]["service_request"]["queue"], "DISPUTES")
            self.assertEqual(original["response"]["service_request"], retry["response"]["service_request"])
            with closing(sqlite3.connect(runtime.directory / "requests.sqlite")) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM requests WHERE queue = 'DISPUTES'").fetchone()[0], 1)
            self.assertEqual(client.post("/api/chat", json={"customer_id": "CUST-2000", "question": " "}).status_code, 422)

    def test_history_survives_restart_and_is_scoped_to_customer(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            def new_client():
                runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
                return TestClient(create_app(runtime=runtime, static_dir=None))

            customer = "CUST-2000"
            other_customer = "CUST-2001"
            thread_id = str(uuid4())
            endpoint = f"/api/conversations/{thread_id}"
            client = new_client()
            first = {
                "customer_id": customer, "conversation_id": thread_id, "turn_id": str(uuid4()),
                "question": "Was my annual fee waived?",
            }
            result = client.post("/api/chat", json=first)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(client.post("/api/chat", json=first).json(), result.json())
            self.assertEqual(client.post("/api/chat", json={**first, "question": "Hello"}).status_code, 409)

            restarted = new_client()
            self.assertEqual(restarted.get("/api/conversations", params={"customer_id": customer})
                             .json()[0]["id"], thread_id)
            self.assertEqual(restarted.get(endpoint, params={"customer_id": customer}).json()["turns"],
                             [result.json()])
            followup = restarted.post("/api/chat", json={
                **first, "turn_id": str(uuid4()), "question": "How much was I short?",
            })
            self.assertEqual(followup.status_code, 200, followup.text)
            self.assertIn("238,000", followup.json()["response"]["claims"][-1]["text"])
            self.assertEqual(restarted.get("/api/conversations", params={"customer_id": other_customer}).json(), [])
            self.assertEqual(restarted.get(endpoint, params={"customer_id": other_customer}).status_code, 404)
            self.assertEqual(restarted.post("/api/chat", json={**first, "customer_id": other_customer}).status_code, 404)

            replay = restarted.post("/api/chat", json={**first, "turn_id": str(uuid4()), "retry_of": first["turn_id"]})
            self.assertEqual(replay.status_code, 200, replay.text)
            self.assertEqual(replay.json()["action_id"], result.json()["action_id"])
            turns = restarted.get(endpoint, params={"customer_id": customer}).json()["turns"]
            self.assertEqual([turn["id"] for turn in turns],
                             [first["turn_id"], followup.json()["id"], replay.json()["id"]])
            with restarted.stream("POST", "/api/chat/stream", json={
                **first, "turn_id": str(uuid4()), "question": "What is my statement balance?",
            }) as stream:
                self.assertEqual(stream.status_code, 200)
                events = [json.loads(line) for line in stream.iter_lines()]
            self.assertEqual(events[0], {"type": "progress", "stage": "conversation"})
            self.assertEqual(events[-2], {"type": "progress", "stage": "validate"})
            self.assertEqual(events[-1]["type"], "complete")
            saved = restarted.get(endpoint, params={"customer_id": customer}).json()["turns"][-1]
            self.assertEqual(saved, events[-1]["turn"])
            self.assertEqual(saved["response"]["sources"]["get_account_state:statement_balance"]["value"], 18700)
            separate_id = str(uuid4())
            separate = restarted.post("/api/chat", json={
                **first, "conversation_id": separate_id, "question": "Hello", "turn_id": str(uuid4()),
            })
            self.assertEqual(separate.status_code, 200)
            self.assertEqual(restarted.delete(endpoint, params={"customer_id": other_customer}).status_code, 404)
            self.assertEqual(restarted.get(endpoint, params={"customer_id": customer}).status_code, 200)
            self.assertEqual(restarted.delete(endpoint, params={"customer_id": customer}).json(), {"deleted": True})
            after_delete = new_client()
            self.assertEqual(after_delete.get(endpoint, params={"customer_id": customer}).status_code, 404)
            self.assertEqual(after_delete.post("/api/chat", json=first).status_code, 404)
            remaining = after_delete.get("/api/conversations", params={"customer_id": customer}).json()
            self.assertEqual([item["id"] for item in remaining], [separate_id])
            with closing(sqlite3.connect(Path(directory) / "conversations.sqlite")) as connection:
                self.assertEqual(connection.execute(
                    "SELECT COUNT(*) FROM chat_turns WHERE conversation_id = ?", (thread_id,),
                ).fetchone()[0], 0)

    def test_changed_policy_drives_status_decisions_and_receipts(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            agent = runtime.agent("normal")
            for key, passage in agent.index.passages.items():
                text = passage.text
                if passage.document_id == "POL-KYC-008":
                    text = text.replace("2 years for high-risk", "20 years for high-risk")
                if passage.document_id == "POL-SVC-006":
                    text = text.replace("SLA 4 hours", "SLA 7 hours")
                if passage.document_id == "POL-SVC-005":
                    text = text.replace("within 5 working days", "within 8 working days")
                agent.index.passages[key] = replace(passage, text=text)

            status = agent.ask("CUST-2008", "Is my KYC done?")
            self.assertIn("Your next refresh is due", status["claims"][0]["text"])
            review = agent.ask("CUST-2008", "Please raise my limit")
            self.assertEqual(review["service_request"]["queue"], "CREDIT_OPS")
            dispute = agent.ask("CUST-2002", "Someone used my card")
            self.assertIn("8 working days", dispute["claims"][0]["text"])
            question = "Please block my card and file a complaint."
            action_id = uuid4().hex
            first, _ = agent.ask_with_trace("CUST-2000", question, action_id=action_id)
            retry, _ = agent.ask_with_trace("CUST-2000", question, action_id=action_id)
            self.assertEqual(first["service_requests"], retry["service_requests"])
            self.assertEqual([receipt["queue"] for receipt in first["service_requests"]],
                             ["CARDS_URGENT", "COMPLAINTS"])
            self.assertEqual(first["service_request"]["sla_hours"], 7)
            conditional = agent.ask("CUST-2000", "Please block my card and file a complaint if needed.")
            self.assertFalse(conditional["service_requests"])
            submit = agent.tools.raise_service_request

            def fail_second(customer_id, queue, reason):
                if queue == "COMPLAINTS":
                    raise sqlite3.OperationalError("simulated write failure")
                return submit(customer_id, queue, reason)

            with patch.object(agent.tools, "raise_service_request", new=fail_second):
                failed = agent.ask("CUST-2000", question)
            self.assertEqual(failed["outcome"], "unavailable")
            self.assertFalse(failed["service_requests"])
            with closing(sqlite3.connect(runtime.directory / "requests.sqlite")) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM requests WHERE queue = 'CARDS_URGENT'").fetchone()[0], 1)

    def test_foreign_markup_uses_the_cited_policy_value(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            agent = runtime.agent("normal")
            passage = agent.index.evidence("POL-FEE-007", "Foreign currency markup")
            agent.index.passages[passage.source] = replace(passage, text=passage.text.replace("3.5%", "4.25%"))
            result = agent.ask("CUST-2000", "What is the foreign currency markup?")
            self.assertIn("4.25%", result["claims"][0]["text"])
            self.assertIn("4.25%", result["sources"][passage.source]["excerpt"])
