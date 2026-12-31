import os
import sqlite3
import threading
import time
from typing import Dict, List

class SharedMemoryManager:
    def __init__(self, db_path: str | None = None, max_turns: int = 8):
        self.db_path = db_path or os.getenv("MEMORY_DB_PATH", "shared_memory.db")
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shared_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_session ON shared_memory(session_id)")

    def add_turn(self, session_id: str, role: str, content: str, provider: str, model_name: str):
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO shared_memory (session_id, role, content, provider, model_name, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (session_id, role, content, provider, model_name, time.time()),
            )

    def get_shared_history(self, session_id: str, max_chars: int = 4000) -> List[Dict[str, str]]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT role, content, provider, model_name
                   FROM shared_memory
                   WHERE session_id = ?
                   ORDER BY id DESC LIMIT ?""",
                (session_id, self.max_turns * 2),
            ).fetchall()

        history: List[Dict[str, str]] = []
        char_count = 0
        for role, content, provider, model_name in reversed(rows):
            if char_count + len(content) > max_chars:
                break
            if role == "assistant":
                formatted = f"[{provider}:{model_name}] {content}"
            else:
                formatted = content
            history.append({"role": role, "content": formatted})
            char_count += len(content)

        return history

    def clear(self, session_id: str):
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM shared_memory WHERE session_id = ?", (session_id,))

    def list_sessions(self) -> List[Dict[str, str]]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT session_id,
                          MIN(CASE WHEN role = 'user' THEN content END) AS title,
                          MAX(timestamp) AS last_ts
                   FROM shared_memory
                   GROUP BY session_id
                   ORDER BY last_ts DESC"""
            ).fetchall()
        return [
            {"session_id": r[0], "title": (r[1] or r[0])[:45]}
            for r in rows
        ]

    def get_last_turn(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT role, content, provider, model_name
                   FROM shared_memory
                   WHERE session_id = ?
                   ORDER BY id DESC LIMIT 2""",
                (session_id,),
            ).fetchall()
        result = []
        for role, content, provider, model_name in reversed(rows):
            formatted = f"[{provider}:{model_name}] {content}" if role == "assistant" else content
            result.append({"role": role, "content": formatted})
        return result
