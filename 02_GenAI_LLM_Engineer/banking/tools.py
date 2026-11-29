import json
import re
import sqlite3
import time
from pathlib import Path
from contextlib import closing, contextmanager
from contextvars import ContextVar
from threading import Lock
from uuid import uuid4

DATA = Path(__file__).resolve().parents[1] / "data"
REQUEST_BATCH = ContextVar("service_request_batch", default=None)


class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


def routing_hours(text):
    match = re.search(r"(?:SLA|within)\s+(\d+)\s+(working days?|hours?)\b", text)
    if not match:
        raise LookupError("Missing service target in routing policy")
    amount, units = match.groups()
    return int(amount) * (24 if units.startswith("working") else 1)


def routing_targets(text):
    targets = {
        queue: routing_hours(line)
        for line in text.splitlines()
        if (match := re.search(r"-> ([A-Z_]+),", line))
        for queue in (match[1],)
    }
    targets["GENERAL"] = routing_hours(next(line for line in text.splitlines() if "must be reviewed" in line))
    return targets


class Tools:
    def __init__(self, db, timeout="periodic", delay=0.4):
        self.accounts = json.loads((DATA / "accounts.json").read_text(encoding="utf-8"))
        self.db = db
        routing = DATA / "policy_corpus" / "POL-SVC-006_service_request_routing.md"
        self.routing_targets = routing_targets(routing.read_text(encoding="utf-8"))
        self.timeout = timeout
        self.delay = delay
        self.calls = 0
        self.lock = Lock()
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                queue TEXT NOT NULL, summary TEXT NOT NULL
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS request_actions (
                action_id TEXT NOT NULL, customer_id TEXT NOT NULL, queue TEXT NOT NULL,
                request_id TEXT NOT NULL REFERENCES requests(request_id),
                PRIMARY KEY (action_id, customer_id, queue)
            )""")

    @contextmanager
    def action(self, action_id, targets=None):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            token = REQUEST_BATCH.set((conn, action_id, self.routing_targets if targets is None else targets))
            try:
                yield
            finally:
                REQUEST_BATCH.reset(token)

    def get_account_state(self, customer_id: str) -> dict:
        time.sleep(self.delay)
        with self.lock:
            self.calls += 1
            timed_out = self.timeout == "always" or (
                self.timeout == "periodic" and self.calls % 12 == 0
            )
        if timed_out:
            raise UpstreamTimeout()
        if customer_id not in self.accounts:
            raise CustomerNotFound()
        return self.accounts[customer_id].copy()

    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        batch = REQUEST_BATCH.get()
        if batch is None:
            with self.action(None):
                return self.raise_service_request(customer_id, category, summary)
        conn, action_id, targets = batch
        if category not in self.routing_targets or category not in targets:
            raise InvalidCategory()
        if customer_id not in self.accounts:
            raise CustomerNotFound()
        request_id = f"SR-{uuid4().hex}"
        if action_id:
            previous = conn.execute(
                "SELECT request_id FROM request_actions WHERE action_id = ? AND customer_id = ? AND queue = ?",
                (action_id, customer_id, category),
            ).fetchone()
            if previous:
                return {"request_id": previous[0], "queue": category, "sla_hours": targets[category]}
        conn.execute("INSERT INTO requests VALUES (?, ?, ?, ?)",
                     (request_id, customer_id, category, summary))
        if action_id:
            conn.execute("INSERT INTO request_actions VALUES (?, ?, ?, ?)",
                         (action_id, customer_id, category, request_id))
        return {"request_id": request_id, "queue": category, "sla_hours": targets[category]}
