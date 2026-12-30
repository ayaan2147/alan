import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "alan_memory.db"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"

st.set_page_config(page_title="Alan — Personal AI", page_icon="🤖", layout="centered")


def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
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
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO memories (created_at, content) VALUES (?, ?)",
            (datetime.now().isoformat(timespec="seconds"), content.strip())
        )


def get_memories():
    with db_connect() as conn:
        return conn.execute(
            "SELECT id, created_at, content FROM memories ORDER BY id DESC LIMIT 100"
        ).fetchall()


def delete_memory(memory_id):
    with db_connect() as conn:
        conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))


def add_task(content, due_at=None):
    with db_connect() as conn:
        conn.execute(
            "INSERT INTO tasks (created_at, due_at, content) VALUES (?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), due_at, content.strip())
        )


def get_tasks(show_done=False):
    with db_connect() as conn:
        if show_done:
            return conn.execute(
                "SELECT * FROM tasks ORDER BY done, due_at IS NULL, due_at, id DESC"
            ).fetchall()
        return conn.execute(
            "SELECT * FROM tasks WHERE done = 0 ORDER BY due_at IS NULL, due_at, id DESC"
        ).fetchall()


def complete_task(task_id):
    with db_connect() as conn:
        conn.execute("UPDATE tasks SET done = 1 WHERE id = ?", (task_id,))


def ollama_models():
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except requests.RequestException:
        return []


def ask_ollama(model, messages, memories, tasks):
    memory_text = "\n".join(f"- {row['content']}" for row in memories) or "- No saved memories."
    task_text = "\n".join(
        f"- {'[DONE] ' if row['done'] else ''}{row['content']}"
        + (f" (due: {row['due_at']})" if row['due_at'] else "")
        for row in tasks
    ) or "- No tasks recorded."

    system_message = {
        "role": "system",
        "content": (
            "You are Alan, a helpful personal AI assistant running locally on the user's computer. "
            "Be clear, practical, and honest about limitations. The user is learning Python and CSIT, "
            "and is interested in coding and defensive cybersecurity. Help with lawful, authorized "
            "learning and defensive work. Do not claim to have performed actions unless the app confirms it. "
            "You cannot directly control the computer except through the app's explicit allowlisted commands. "
            "For destructive, sensitive, or external actions, explain the risk and require a human to do it. "
            "Current saved user memories:\n" + memory_text +
            "\nCurrent task list:\n" + task_text
        )
    }
    payload = {"model": model, "messages": [system_message] + messages, "stream": False}
    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()
    return response.json()["message"]["content"]


def run_allowlisted_app(app_name):
    # Only known applications are supported. Never pass user-provided shell commands.
    if sys.platform != "win32":
        return False, "This first version's app launcher is configured for Windows."
    allowlist = {
        "notepad": ["notepad.exe"],
        "calculator": ["calc.exe"],
        "paint": ["mspaint.exe"],
        "vscode": ["code"],
    }
    command = allowlist.get(app_name.lower().strip())
    if not command:
        return False, "Allowed apps: notepad, calculator, paint, vscode."
    try:
        subprocess.Popen(command, shell=False)
        return True, f"Requested launch: {app_name}."
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Could not launch {app_name}: {exc}. Check that it is installed and available."


init_db()
st.title("🤖 Alan — Personal AI")
st.caption("Local-first assistant • Python • Ollama • SQLite")

with st.sidebar:
    st.header("Settings")
    models = ollama_models()
    if models:
        default_index = next((i for i, name in enumerate(models) if name.startswith("qwen2.5:3b")), 0)
        model = st.selectbox("Local model", models, index=default_index)
        st.success("Ollama is reachable.")
    else:
        model = DEFAULT_MODEL
        st.error("Ollama not detected. Install it, start it, and download a model.")
        st.code("ollama pull qwen2.5:3b", language="powershell")
    st.divider()
    st.markdown("**Quick commands**")
    st.code(
        "/remember I prefer concise explanations\n"
        "/memories\n"
        "/task Finish Python assignment\n"
        "/tasks\n"
        "/open notepad",
        language="text"
    )
    st.caption("This app stores memories and tasks in alan_memory.db beside app.py.")

tab_chat, tab_memory, tab_tasks = st.tabs(["Chat", "Memory", "Tasks"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask Alan something…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        reply = None
        stripped = prompt.strip()
        lower = stripped.lower()

        if lower.startswith("/remember "):
            content = stripped[len("/remember "):].strip()
            if content:
                save_memory(content)
                reply = "Saved that to your local memory."
            else:
                reply = "Usage: /remember the information you want me to save"
        elif lower == "/memories":
            rows = get_memories()
            reply = "\n".join(f"- **#{r['id']}** {r['content']}" for r in rows) or "No saved memories yet."
        elif lower.startswith("/task "):
            content = stripped[len("/task "):].strip()
            if content:
                add_task(content)
                reply = f"Added task: **{content}**"
            else:
                reply = "Usage: /task task description"
        elif lower == "/tasks":
            rows = get_tasks()
            reply = "\n".join(
                f"- **#{r['id']}** {r['content']}" + (f" — due {r['due_at']}" if r['due_at'] else "")
                for r in rows
            ) or "No open tasks."
        elif lower.startswith("/open "):
            app_name = stripped[len("/open "):].strip().lower()
            ok, message = run_allowlisted_app(app_name)
            reply = ("✅ " if ok else "⚠️ ") + message
        elif lower == "/help":
            reply = (
                "Commands:\n"
                "- `/remember your note` — save a memory\n"
                "- `/memories` — show saved memories\n"
                "- `/task task description` — add a task\n"
                "- `/tasks` — show open tasks\n"
                "- `/open notepad` — launch an allowlisted Windows app\n"
                "- `/help` — show commands"
            )
        else:
            with st.spinner("Thinking locally…"):
                try:
                    context = st.session_state.messages[-12:]
                    reply = ask_ollama(model, context, get_memories(), get_tasks(show_done=True))
                except requests.ConnectionError:
                    reply = "I can't reach Ollama. Make sure Ollama is running and a model is downloaded."
                except requests.Timeout:
                    reply = "The local model took too long to respond. Try a smaller model or shorter prompt."
                except requests.RequestException as exc:
                    reply = f"Local AI request failed: {exc}"
                except (KeyError, ValueError) as exc:
                    reply = f"Unexpected response from Ollama: {exc}"

        if reply is not None:
            with st.chat_message("assistant"):
                st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

with tab_memory:
    st.subheader("Saved personal memory")
    st.caption("Use `/remember ...` in chat to save a note. Memories remain on this computer.")
    memories = get_memories()
    if not memories:
        st.info("No memories saved yet.")
    for row in memories:
        c1, c2 = st.columns([5, 1])
        c1.write(row["content"])
        c1.caption(f"Saved {row['created_at']}")
        if c2.button("Delete", key=f"del_mem_{row['id']}"):
            delete_memory(row["id"])
            st.rerun()

with tab_tasks:
    st.subheader("Tasks")
    with st.form("add_task_form", clear_on_submit=True):
        task_text = st.text_input("Task description", placeholder="Finish Python assignment")
        due_text = st.text_input("Optional due date/time", placeholder="2026-10-12 18:00")
        submitted = st.form_submit_button("Add task")
        if submitted:
            if task_text.strip():
                due_at = due_text.strip() or None
                add_task(task_text.strip(), due_at)
                st.success("Task added.")
                st.rerun()
            else:
                st.warning("Enter a task description.")

    for row in get_tasks(show_done=True):
        cols = st.columns([4, 2, 1])
        label = ("✅ " if row["done"] else "⬜ ") + row["content"]
        cols[0].write(label)
        cols[1].caption(row["due_at"] or "No due date")
        if not row["done"] and cols[2].button("Done", key=f"done_{row['id']}"):
            complete_task(row["id"])
            st.rerun()

st.divider()
st.caption("Privacy: local model requests stay on this computer. Do not expose this app directly to the public internet.")
