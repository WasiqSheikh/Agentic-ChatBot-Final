"""Streamlit chatbot UI with tools, RAG, HITL stock purchase, UUID threads, SQLite."""

import os
import re
import tempfile
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from backend import as_text, chatbot, get_all_threads, ingest_rag_document


def clean_math_text(text: str) -> str:
    """Turn common LaTeX math into readable chat text."""
    if not text:
        return text

    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    replacements = {
        r"\times": "×",
        r"\div": "÷",
        r"\cdot": "·",
        r"\approx": "≈",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\neq": "≠",
        r"\,": "",
        "{,}": ",",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


st.set_page_config(
    page_title="Agentic Chatbot (HITL)",
    page_icon="🤖",
    layout="centered",
)


def generate_thread_id() -> str:
    """Every new conversation gets a unique UUID."""
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def reset_chat() -> None:
    st.session_state.thread_id = generate_thread_id()
    st.session_state.message_history = []
    st.session_state.pending_hitl = None
    add_thread(st.session_state.thread_id)


def load_conversation(thread_id: str) -> list[dict]:
    """Read SQLite checkpoints for this UUID and convert for the UI."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])

    ui_messages: list[dict] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            # Skip tool-call placeholders that have no visible assistant text.
            if message.tool_calls and not as_text(message):
                continue
            role = "assistant"
        else:
            continue
        ui_messages.append({"role": role, "content": clean_math_text(as_text(message))})
    return ui_messages


def get_pending_interrupt(thread_id: str):
    """Return the first unresolved LangGraph interrupt for a thread, or None."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state_snapshot = chatbot.get_state(config)

        direct_interrupts = getattr(state_snapshot, "interrupts", ()) or ()
        if direct_interrupts:
            return direct_interrupts[0]

        tasks = getattr(state_snapshot, "tasks", ()) or ()
        for task in tasks:
            task_interrupts = getattr(task, "interrupts", ()) or ()
            if task_interrupts:
                return task_interrupts[0]
    except Exception:
        return None

    return None


def save_pending_interrupt(thread_id: str, interrupt_object) -> None:
    """Save the pending interrupt prompt inside Streamlit session state."""
    st.session_state.pending_hitl = {
        "thread_id": thread_id,
        "prompt": str(interrupt_object.value),
    }


def sync_pending_interrupt(thread_id: str) -> None:
    """Keep Streamlit HITL state aligned with the LangGraph checkpoint."""
    pending_interrupt = get_pending_interrupt(thread_id)
    if pending_interrupt is not None:
        save_pending_interrupt(thread_id, pending_interrupt)
        return

    current_pending = st.session_state.get("pending_hitl")
    if current_pending is not None and current_pending.get("thread_id") == thread_id:
        st.session_state.pending_hitl = None


def stream_assistant_reply(stream_input, config: dict) -> str:
    """Stream one graph run into the assistant chat bubble; return collected text."""
    status_holder = {"box": None}
    answer_box = st.empty()
    collected = ""

    for message_chunk, _metadata in chatbot.stream(
        stream_input,
        config=config,
        stream_mode="messages",
    ):
        if isinstance(message_chunk, ToolMessage):
            tool_name = getattr(message_chunk, "name", "tool")
            if status_holder["box"] is None:
                status_holder["box"] = st.status(
                    f"Using `{tool_name}` …",
                    expanded=True,
                )
            else:
                status_holder["box"].update(
                    label=f"Using `{tool_name}` …",
                    state="running",
                    expanded=True,
                )

        if isinstance(message_chunk, AIMessage) and message_chunk.content:
            content = message_chunk.content
            if isinstance(content, str):
                collected += content
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, str):
                        collected += block
                    elif isinstance(block, dict) and block.get("text"):
                        collected += str(block["text"])
            answer_box.markdown(clean_math_text(collected))

    pending_interrupt = get_pending_interrupt(config["configurable"]["thread_id"])
    if pending_interrupt is not None:
        save_pending_interrupt(config["configurable"]["thread_id"], pending_interrupt)
        if not collected:
            collected = (
                "This stock purchase requires your approval. "
                "Use Approve Purchase or Reject Purchase below."
            )
            answer_box.markdown(collected)

    ai_message = clean_math_text(collected)

    if status_holder["box"] is not None:
        if pending_interrupt is not None:
            status_holder["box"].update(
                label="Waiting for human approval",
                state="complete",
                expanded=False,
            )
        else:
            status_holder["box"].update(
                label="Tool finished",
                state="complete",
                expanded=False,
            )

    if not ai_message and pending_interrupt is None:
        state = chatbot.get_state(config=config)
        saved_messages = state.values.get("messages", [])
        if saved_messages:
            ai_message = clean_math_text(as_text(saved_messages[-1]))
            if ai_message:
                answer_box.markdown(ai_message)

    return ai_message or ""


def resume_hitl_execution(decision: str) -> None:
    """Resume an interrupted LangGraph run with yes/no from the human."""
    pending_hitl = st.session_state.get("pending_hitl")
    if not pending_hitl:
        st.warning("There is no pending action to approve or reject.")
        return

    interrupted_thread_id = pending_hitl["thread_id"]
    resume_config = {
        "configurable": {"thread_id": interrupted_thread_id},
        "metadata": {"thread_id": interrupted_thread_id},
        "run_name": "hitl_resume_trace",
    }

    try:
        with st.chat_message("assistant"):
            ai_message = stream_assistant_reply(
                Command(resume=decision),
                resume_config,
            )

        if ai_message:
            st.session_state.message_history.append(
                {"role": "assistant", "content": ai_message}
            )

        next_interrupt = get_pending_interrupt(interrupted_thread_id)
        if next_interrupt is not None:
            save_pending_interrupt(interrupted_thread_id, next_interrupt)
        else:
            st.session_state.pending_hitl = None

        st.rerun()
    except Exception as error:
        st.error(f"Could not resume the requested action: {error}")


# First load: restore thread list from chatbot.db (survives refresh/restart)
if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = get_all_threads()

if "thread_id" not in st.session_state:
    if st.session_state.chat_threads:
        st.session_state.thread_id = st.session_state.chat_threads[0]
    else:
        st.session_state.thread_id = generate_thread_id()

if "message_history" not in st.session_state:
    st.session_state.message_history = load_conversation(st.session_state.thread_id)

if "pending_hitl" not in st.session_state:
    st.session_state.pending_hitl = None

add_thread(st.session_state.thread_id)
sync_pending_interrupt(st.session_state.thread_id)

with st.sidebar:
    st.title("My Conversations")
    if st.button("New Chat", use_container_width=True):
        reset_chat()
        st.rerun()

    st.caption("Active thread")
    st.code(st.session_state.thread_id, language=None)

    for thread_id in reversed(st.session_state.chat_threads):
        label = f"Chat · {thread_id[:8]}"
        if st.button(label, key=thread_id, use_container_width=True):
            st.session_state.thread_id = thread_id
            st.session_state.message_history = load_conversation(thread_id)
            sync_pending_interrupt(thread_id)
            st.rerun()

st.title("🤖 Agentic Chatbot (HITL)")
st.caption("LangGraph + Groq · Tools · RAG · Human-in-the-loop · SQLite")

for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.markdown(clean_math_text(message["content"]))

pending_hitl = st.session_state.get("pending_hitl")
current_thread_has_pending_hitl = (
    pending_hitl is not None
    and pending_hitl.get("thread_id") == st.session_state.thread_id
)

if current_thread_has_pending_hitl:
    st.warning(f"Human approval required\n\n{pending_hitl['prompt']}")
    approve_column, reject_column = st.columns(2)

    with approve_column:
        if st.button(
            "Approve Purchase",
            key=f"approve_{st.session_state.thread_id}",
            type="primary",
            use_container_width=True,
        ):
            resume_hitl_execution("yes")

    with reject_column:
        if st.button(
            "Reject Purchase",
            key=f"reject_{st.session_state.thread_id}",
            use_container_width=True,
        ):
            resume_hitl_execution("no")

submission = st.chat_input(
    "Type here or attach a PDF",
    accept_file=True,
    file_type=["pdf"],
    disabled=current_thread_has_pending_hitl,
)

user_input = None

if submission:
    user_input = submission.text
    uploaded_files = submission.files

    if uploaded_files:
        uploaded_pdf = uploaded_files[0]
        temporary_file_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temporary_file:
                temporary_file.write(uploaded_pdf.getvalue())
                temporary_file_path = temporary_file.name

            with st.spinner(f"Processing {uploaded_pdf.name}..."):
                ingest_result = ingest_rag_document(temporary_file_path)

            st.toast(
                (
                    f"{uploaded_pdf.name} processed successfully. "
                    f"{ingest_result['pages']} pages, {ingest_result['chunks']} chunks."
                ),
                icon="✅",
            )
        except Exception as error:
            st.error(f"PDF processing failed: {error}")
        finally:
            if temporary_file_path and os.path.exists(temporary_file_path):
                os.remove(temporary_file_path)

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "metadata": {"thread_id": st.session_state.thread_id},
        "run_name": "chat_trace",
    }

    with st.chat_message("assistant"):
        ai_message = stream_assistant_reply(
            {"messages": [HumanMessage(content=user_input)]},
            config,
        )

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_message or ""}
    )
    for saved_id in get_all_threads():
        add_thread(saved_id)

    if (
        st.session_state.get("pending_hitl") is not None
        and st.session_state.pending_hitl.get("thread_id") == st.session_state.thread_id
    ):
        st.rerun()
