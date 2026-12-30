import subprocess
import sys

import requests
import streamlit as st

from alan_core import (
    DEFAULT_MODEL,
    add_task,
    ask_ollama,
    complete_task,
    delete_memory,
    get_memories,
    get_tasks,
    init_db,
    ollama_models,
    save_memory,
)

st.set_page_config(page_title="Alan — Personal AI", page_icon="🤖", layout="centered")


def run_allowlisted_app(app_name):
    """Launch only explicitly supported Windows applications."""
    if sys.platform != "win32":
        return False, "This app launcher is configured for Windows."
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
        return False, f"Could not launch {app_name}: {exc}."


init_db()
st.title("🤖 Alan — Personal AI")
st.caption("Local-first assistant • Shared Alan Core • Ollama • SQLite")

with st.sidebar:
    st.header("Settings")
    models = ollama_models()
    if models:
        default_index = next(
            (i for i, name in enumerate(models) if name.startswith(DEFAULT_MODEL)),
            0,
        )
        model = st.selectbox("Local model", models, index=default_index)
        st.success("Ollama is reachable.")
    else:
        model = DEFAULT_MODEL
        st.error("Ollama not detected. Start Ollama and download a model.")
        st.code(f"ollama pull {DEFAULT_MODEL}", language="powershell")
    st.divider()
    st.markdown("**Quick commands**")
    st.code(
        "/remember I prefer concise explanations\n"
        "/memories\n"
        "/task Finish Python assignment\n"
        "/tasks\n"
        "/open notepad",
        language="text",
    )
    st.caption("Memory and tasks are stored locally in alan_memory.db.")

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

        stripped = prompt.strip()
        lower = stripped.lower()
        reply = None

        if lower.startswith("/remember "):
            content = stripped[len("/remember "):].strip()
            if content:
                save_memory(content)
                reply = "Saved that to your local memory."
            else:
                reply = "Usage: /remember the information you want me to save"
        elif lower == "/memories":
            rows = get_memories()
            reply = "\n".join(
                f"- **#{row['id']}** {row['content']}" for row in rows
            ) or "No saved memories yet."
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
                f"- **#{row['id']}** {row['content']}"
                + (f" — due {row['due_at']}" if row["due_at"] else "")
                for row in rows
            ) or "No open tasks."
        elif lower.startswith("/open "):
            ok, message = run_allowlisted_app(stripped[len("/open "):].strip())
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
                    reply = ask_ollama(
                        st.session_state.messages[-12:],
                        model=model,
                        voice=False,
                    )
                except requests.ConnectionError:
                    reply = "I can't reach Ollama. Make sure it is running."
                except requests.Timeout:
                    reply = "The local model took too long. Try a shorter prompt."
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
    st.caption("Use /remember ... in chat to save a note. Memories remain on this computer.")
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
        due_text = st.text_input("Optional due date/time", placeholder="2026-12-31 18:00")
        submitted = st.form_submit_button("Add task")
        if submitted:
            if task_text.strip():
                add_task(task_text.strip(), due_text.strip() or None)
                st.success("Task added.")
                st.rerun()
            else:
                st.warning("Enter a task description.")

    for row in get_tasks(show_done=True):
        cols = st.columns([4, 2, 1])
        cols[0].write(("✅ " if row["done"] else "⬜ ") + row["content"])
        cols[1].caption(row["due_at"] or "No due date")
        if not row["done"] and cols[2].button("Done", key=f"done_{row['id']}"):
            complete_task(row["id"])
            st.rerun()

st.divider()
st.caption("Privacy: model requests run through local Ollama. Do not expose this app directly to the public internet.")
