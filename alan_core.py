"""Shared services for Alan's text and voice interfaces.

This module keeps SQLite storage and Ollama communication in one place.
It reuses the existing alan_memory.db schema and never deletes user data.
"""
import sqlite3
from datetime import datetime
from pathlib import Path

import requests

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "alan_memory.db"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:1.5b"


def db_connect():
    """Open the existing local Alan database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create missing tables without modifying existing records or tables."""
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                content TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                due_at TEXT,
                content TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0
            )
        """)


def save_memory(content):
    content = content.strip()
    if not content:
        raise ValueError("Memory cannot be empty.")
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO memories (created_at, content) VALUES (?, ?)",
            (datetime.now().isoformat(timespec="seconds"), content),
        )


def get_memories(limit=100):
    with db_connect() as conn:
        return conn.execute(
            "SELECT id, created_at, content FROM memories ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def delete_memory(memory_id):
    with db_connect() as conn:
        conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))


def add_task(content, due_at=None):
    content = content.strip()
    if not content:
        raise ValueError("Task cannot be empty.")
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO tasks (created_at, due_at, content) VALUES (?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), due_at, content),
        )


def get_tasks(show_done=False):
    with db_connect() as conn:
        if show_done:
            return conn.execute(
                "SELECT * FROM tasks ORDER BY done, due_at IS NULL, due_at, id DESC"
            ).fetchall()
        return conn.execute(
            "SELECT * FROM tasks WHERE done = 0 "
            "ORDER BY due_at IS NULL, due_at, id DESC"
        ).fetchall()


def complete_task(task_id):
    with db_connect() as conn:
        conn.execute("UPDATE tasks SET done = 1 WHERE id = ?", (task_id,))


def ollama_models():
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
        response.raise_for_status()
        return [item["name"] for item in response.json().get("models", [])]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []


def build_system_message(memories=None, tasks=None, voice=False):
    """Build the common Alan identity and local context for either interface."""
    memory_lines = [
        f"- {row['content']}" for row in (memories if memories is not None else get_memories())
    ] or ["- No saved memories."]
    task_rows = tasks if tasks is not None else get_tasks(show_done=True)
    task_lines = [
        f"- {'[DONE] ' if row['done'] else ''}{row['content']}"
        + (f" (due: {row['due_at']})" if row['due_at'] else "")
        for row in task_rows
    ] or ["- No tasks recorded."]

    style = (
        "Keep spoken answers concise and easy to say aloud. "
        if voice else "Be clear, practical, and appropriately detailed. "
    )
    return {
        "role": "system",
        "content": (
            "You are Alan, a helpful personal AI assistant running locally on the user's computer. "
            "Respond in English. " + style
            + "The user is learning programming and is interested in coding and defensive cybersecurity. "
            "Help with lawful, authorized learning and defensive work. "
            "Do not claim to have performed actions unless the application confirms it. "
            "You cannot directly control the computer except through explicit application features. "
            "For destructive, sensitive, or external actions, explain the risk and require human confirmation. "
            "\nSaved memories:\n" + "\n".join(memory_lines)
            + "\nTasks:\n" + "\n".join(task_lines)
        ),
    }


def ask_ollama(messages, model=DEFAULT_MODEL, voice=False, timeout=180):
    """Send a conversation to the shared local Ollama engine."""
    init_db()
    conversation = list(messages)
    if not conversation or conversation[0].get("role") != "system":
        conversation.insert(0, build_system_message(voice=voice))
    payload = {
        "model": model,
        "messages": conversation,
        "stream": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 120 if voice else 512,
            "temperature": 0.3,
        },
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
