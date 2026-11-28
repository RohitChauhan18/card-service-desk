import json
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import chromadb
from fastapi.testclient import TestClient

from banking.api import DemoRuntime, create_app


class ApiTest(unittest.TestCase):
    def test_chat_contract_and_idempotent_retry(self):
        with (
            TemporaryDirectory() as directory,
            patch("banking.retrieval.chromadb.PersistentClient",
                  side_effect=lambda path, settings: chromadb.EphemeralClient(settings=settings)),
        ):
            runtime = DemoRuntime(Path(directory), "concept", model=None, delay=0)
            client = TestClient(create_app(runtime=runtime, static_dir=None))
            config = client.get("/api/demo").json()
            self.assertEqual(set(config["customers"][0]), {"id", "product"})

            def ask(question, **options):
                payload = {"question": question, "customer_id": "CUST-2000", **options}
                result = client.post("/api/chat", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                return result.json()

            greeting = ask("hello", fault="timeout")
            self.assertIn("How can I help", greeting["response"]["message"])
            self.assertEqual([event["stage"] for event in greeting["trace"]["events"]], ["conversation"])
            self.assertIsNone(greeting["response"]["service_request"])

            fee = ask("Was my annual fee waived?")
            self.assertEqual(fee["topic"], "annual")
            shortfall = ask("How much was I short?", previous_topic=fee["topic"])
            self.assertIn("238,000", shortfall["response"]["claims"][-1]["text"])
            self.assertTrue(shortfall["response"]["sources"])
            timeout = ask("Was my annual fee waived?", fault="timeout")
            self.assertEqual(timeout["response"]["outcome"], "unavailable")

            dispute = config["scenarios"][1]
            action_id = str(uuid4())
            original = ask(dispute["question"], customer_id=dispute["customer_id"], action_id=action_id)
            retry = ask(dispute["question"], customer_id=dispute["customer_id"], action_id=action_id)
            self.assertEqual(original["response"]["service_request"]["queue"], "DISPUTES")
            self.assertEqual(original["response"]["service_request"], retry["response"]["service_request"])
            with closing(sqlite3.connect(runtime.directory / "requests.sqlite")) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 1)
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
