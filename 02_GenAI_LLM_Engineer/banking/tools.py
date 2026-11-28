import json
import sqlite3
import time
from pathlib import Path
from contextlib import closing, contextmanager
from contextvars import ContextVar
from threading import Lock
from uuid import uuid4

DATA = Path(__file__).resolve().parents[1] / "data"
ACTION_ID = ContextVar("service_request_action_id", default=None)


class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


# Working-day SLAs are encoded as multiples of 24 in the integer tool field.
SLA_HOURS = {
    "CARDS_URGENT": 4, "DISPUTES": 48, "SELFSERVE": 24,
    "CREDIT_OPS": 72, "PAYMENTS": 48, "COMPLAINTS": 120, "GENERAL": 24,
}


class Tools:
    def __init__(self, db, timeout="periodic", delay=0.4):
        self.accounts = json.loads((DATA / "accounts.json").read_text(encoding="utf-8"))
        self.db = db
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
    def action(self, action_id):
        token = ACTION_ID.set(action_id)
        try:
            yield
        finally:
            ACTION_ID.reset(token)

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
        if category not in SLA_HOURS:
            raise InvalidCategory()
        if customer_id not in self.accounts:
            raise CustomerNotFound()
        request_id = f"SR-{uuid4().hex}"
        action_id = ACTION_ID.get()
        with closing(sqlite3.connect(self.db)) as conn, conn:
            if action_id:
                conn.execute("BEGIN IMMEDIATE")
                previous = conn.execute(
                    "SELECT request_id FROM request_actions WHERE action_id = ? AND customer_id = ? AND queue = ?",
                    (action_id, customer_id, category),
                ).fetchone()
                if previous:
                    return {"request_id": previous[0], "queue": category, "sla_hours": SLA_HOURS[category]}
            conn.execute("INSERT INTO requests VALUES (?, ?, ?, ?)",
                         (request_id, customer_id, category, summary))
            if action_id:
                conn.execute("INSERT INTO request_actions VALUES (?, ?, ?, ?)",
                             (action_id, customer_id, category, request_id))
        return {"request_id": request_id, "queue": category, "sla_hours": SLA_HOURS[category]}
