"""
Chat Persistence Store
----------------------
Persists chat sessions and messages (including retrieved source attributions)
in SQLite so conversations survive page reloads.
"""

from datetime import datetime
import json
import os
import sqlite3
import uuid

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")


def _get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_chat_db():
    """Create chat_sessions and chat_messages tables if they do not exist."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                time_label TEXT NOT NULL,
                sources_json TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def load_user_sessions(user_id: str) -> dict:
    """Load all sessions and messages for a given user_id."""
    init_chat_db()
    with _get_conn() as conn:
        session_rows = conn.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM chat_sessions
            WHERE user_id = ?
            ORDER BY updated_at DESC
            """,
            (user_id,),
        ).fetchall()

        sessions = {}
        for sid, title, created_at, updated_at in session_rows:
            msg_rows = conn.execute(
                """
                SELECT role, content, time_label, sources_json
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (sid,),
            ).fetchall()

            messages = []
            for role, content, time_label, sources_json in msg_rows:
                try:
                    sources = json.loads(sources_json or "[]")
                except json.JSONDecodeError:
                    sources = []
                messages.append({
                    "role": role,
                    "content": content,
                    "time": time_label,
                    "sources": sources,
                })

            try:
                created_dt = datetime.fromisoformat(created_at)
            except ValueError:
                created_dt = datetime.now()

            sessions[sid] = {
                "title": title,
                "messages": messages,
                "created": created_dt,
            }
    return sessions


def create_session(user_id: str, title: str = "Untitled conversation") -> tuple[str, dict]:
    """Create and persist a new chat session."""
    init_chat_db()
    sid = str(uuid.uuid4())
    now = datetime.now()
    now_iso = now.isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (id, user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (sid, user_id, title, now_iso, now_iso),
        )
        conn.commit()
    return sid, {"title": title, "messages": [], "created": now}


def update_session_title(session_id: str, title: str) -> None:
    """Update a session's title and updated_at timestamp."""
    init_chat_db()
    now_iso = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, now_iso, session_id),
        )
        conn.commit()


def append_message(
    session_id: str,
    role: str,
    content: str,
    time_label: str,
    sources: list[dict] | None = None,
) -> None:
    """Persist a chat message and its optional source attributions."""
    init_chat_db()
    now_iso = datetime.now().isoformat()
    sources_json = json.dumps(sources or [])
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, time_label, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, time_label, sources_json, now_iso),
        )
        conn.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
            (now_iso, session_id),
        )
        conn.commit()


def delete_session(session_id: str) -> None:
    """Delete a chat session and all its messages."""
    init_chat_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
        conn.commit()
