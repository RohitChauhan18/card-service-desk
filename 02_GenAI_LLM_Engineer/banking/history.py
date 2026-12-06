import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


class ConversationNotFound(Exception):
    pass


class History:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, title TEXT NOT NULL,
                    updated_at TEXT NOT NULL, topic TEXT
                );
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id TEXT NOT NULL, conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    payload TEXT NOT NULL, PRIMARY KEY (conversation_id, id)
                );
                CREATE INDEX IF NOT EXISTS conversation_customer ON conversations(customer_id, updated_at);
                CREATE TABLE IF NOT EXISTS deleted_conversations (id TEXT PRIMARY KEY);
            """)

    def connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def list(self, customer_id):
        with closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute("""
                SELECT id, title, updated_at FROM conversations
                WHERE customer_id = ? AND EXISTS (
                    SELECT 1 FROM chat_turns WHERE conversation_id = conversations.id
                )
                ORDER BY updated_at DESC
            """, (customer_id,))]

    def thread(self, customer_id, conversation_id):
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN")
            row = connection.execute("""
                SELECT id, title, topic FROM conversations WHERE id = ? AND customer_id = ?
            """, (conversation_id, customer_id)).fetchone()
            if row is None:
                raise ConversationNotFound()
            turns = connection.execute("""
                SELECT payload FROM chat_turns WHERE conversation_id = ? ORDER BY rowid
            """, (conversation_id,))
            return {**dict(row), "turns": [json.loads(turn["payload"]) for turn in turns]}

    def recent_context(self, conversation_id, *, before_turn=None):
        with closing(self.connect()) as connection:
            rows = connection.execute("""
                SELECT payload FROM chat_turns
                WHERE conversation_id = ? AND (
                    ? IS NULL OR rowid < (
                        SELECT rowid FROM chat_turns WHERE conversation_id = ? AND id = ?
                    )
                )
                ORDER BY rowid DESC LIMIT 3
            """, (conversation_id, before_turn, conversation_id, before_turn)).fetchall()
        context = []
        for row in reversed(rows):
            turn = json.loads(row["payload"])
            reply = turn.get("response", {})
            facts = " ".join(claim["text"] for claim in reply.get("claims", []))
            context.append({"question": turn["question"][:500],
                            "reply": " ".join((reply.get("message", ""), facts)).strip()[:800]})
        return tuple(context)

    def open(self, customer_id, conversation_id, question):
        now = datetime.now(timezone.utc).isoformat()
        title = " ".join(question.split())
        if len(title) > 80:
            title = title[:77] + "..."
        with closing(self.connect()) as connection, connection:
            connection.execute("""
                INSERT OR IGNORE INTO conversations(id, customer_id, title, updated_at)
                SELECT ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM deleted_conversations WHERE id = ?)
            """, (conversation_id, customer_id, title, now, conversation_id))
            row = connection.execute("""
                SELECT topic FROM conversations WHERE id = ? AND customer_id = ?
            """, (conversation_id, customer_id)).fetchone()
            if row is None:
                raise ConversationNotFound()
            return row["topic"]

    def delete(self, customer_id, conversation_id):
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            owner = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND customer_id = ?", (conversation_id, customer_id),
            ).fetchone()
            if owner is None:
                raise ConversationNotFound()
            connection.execute("DELETE FROM chat_turns WHERE conversation_id = ?", (conversation_id,))
            connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            connection.execute("INSERT INTO deleted_conversations(id) VALUES (?)", (conversation_id,))

    def find_turn(self, conversation_id, turn_id):
        with closing(self.connect()) as connection:
            row = connection.execute("""
                SELECT payload FROM chat_turns WHERE id = ? AND conversation_id = ?
            """, (turn_id, conversation_id)).fetchone()
            return json.loads(row["payload"]) if row else None

    def append(self, conversation_id, turn):
        now = datetime.now(timezone.utc).isoformat()
        with closing(self.connect()) as connection, connection:
            connection.execute("""
                INSERT INTO chat_turns(id, conversation_id, payload) VALUES (?, ?, ?)
            """, (turn["id"], conversation_id, json.dumps(turn)))
            connection.execute("""
                UPDATE conversations SET topic = ?, updated_at = ? WHERE id = ?
            """, (turn["topic"], now, conversation_id))
