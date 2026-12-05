import hmac
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from streamlit.runtime.scriptrunner import get_script_run_ctx

from interview_prep_agent.graph import build_interview_graph, make_initial_state, serde
from interview_prep_agent.jd import extract_job_spec
from interview_prep_agent.retriever import EmptyExtractionError, ingest, load_text
from voice import dictation, speak_button


@st.cache_resource
def get_graph() -> CompiledStateGraph:
    # The checkpointer lives here so graph state survives Streamlit reruns.
    # It is in-memory: a server restart loses in-flight interviews.
    return build_interview_graph.compile(checkpointer=InMemorySaver(serde=serde))


def session_collection() -> str:
    """One Qdrant collection per browser session; ingest() recreates its collection."""
    ctx = get_script_run_ctx()
    if "collection" not in st.session_state:
        sid = ctx.session_id if ctx else uuid.uuid4().hex
        st.session_state.collection = f"notes-{sid}"
    return str(st.session_state.collection)


def write_temp(data: bytes, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
    return Path(f.name)


def config() -> RunnableConfig:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def start(notes: Any, jd: Any, role: str, topic: str) -> None:
    collection = session_collection()
    path = write_temp(notes.getvalue(), Path(notes.name).suffix)
    try:
        ingest(path, collection)
    finally:
        path.unlink(missing_ok=True)

    if jd is not None:
        jd_path = write_temp(jd.getvalue(), Path(jd.name).suffix)
        try:
            jd_text = load_text(jd_path)
        finally:
            jd_path.unlink(missing_ok=True)
        spec = extract_job_spec(jd_text)
        role, topics = spec.role, spec.topics
    else:
        topics = [topic]

    st.session_state.thread_id = uuid.uuid4().hex
    state = make_initial_state(st.session_state.thread_id, role, topics, collection)
    st.session_state.result = get_graph().invoke(state, config())
    st.session_state.stage = "interview"
    st.session_state.answer_n = 0


def setup_screen() -> None:
    st.title("Interview prep")
    notes = st.file_uploader(
        "Your notes (markdown, text or PDF)", type=["md", "txt", "pdf"]
    )
    jd = st.file_uploader("Job description (optional)", type=["md", "txt", "pdf"])
    role = topic = ""
    if jd is None:
        st.caption("No job description? Give a role and a single topic instead.")
        role = st.text_input("Role")
        topic = st.text_input("Topic")

    if st.button("Start", type="primary"):
        if notes is None:
            st.error("Upload your notes first.")
        elif jd is None and not (role.strip() and topic.strip()):
            st.error("Upload a job description, or enter a role and a topic.")
        else:
            try:
                with st.spinner("Preparing your interview..."):
                    start(notes, jd, role.strip(), topic.strip())
            except EmptyExtractionError as e:
                st.error(str(e))
            else:
                st.rerun()


def interview_screen() -> None:
    result = st.session_state.result
    snapshot = get_graph().get_state(config()).values
    st.subheader(
        f"Topic {snapshot['topic_index'] + 1} of {len(snapshot['topics'])}: "
        f"{snapshot['current_topic']}"
    )
    st.caption(f"Difficulty {snapshot['current_difficulty']}")
    question = result["__interrupt__"][0].value["question"]
    text_col, speak_col = st.columns([12, 1])
    text_col.markdown(f"**{question}**")
    with speak_col:
        speak_button(question)

    answer_key = f"answer_{st.session_state.answer_n}"
    dictation(answer_key)
    answer = st.text_area("Your answer", height=300, key=answer_key)
    submitted = st.button("Submit", type="primary")

    if submitted:
        with st.spinner("Evaluating..."):
            st.session_state.result = get_graph().invoke(
                Command(resume=answer), config()
            )
        st.session_state.answer_n += 1
        if "__interrupt__" not in st.session_state.result:
            st.session_state.stage = "report"
        st.rerun()


def report_screen() -> None:
    result = st.session_state.result
    st.title("Report")

    for i, answer in enumerate(result["answers"], start=1):
        st.markdown(
            f"**Q{i}** · difficulty {answer.question.difficulty} · "
            f"score {answer.evaluation.score}"
        )
        st.write(answer.evaluation.feedback)

    st.subheader("Topics")
    st.markdown("**Strong:** " + (", ".join(result["strong_topics"]) or "none"))
    st.markdown("**Weak:** " + (", ".join(result["weak_topics"]) or "none"))

    st.subheader("Learning plan")
    for plan_topic, items in (result["learning_plan"] or {}).items():
        st.markdown(f"**{plan_topic}**")
        for item in items:
            st.markdown(f"- {item}")

    if st.button("Start over"):
        for key in ("stage", "result", "thread_id", "answer_n"):
            st.session_state.pop(key, None)
        st.rerun()


def password_gate() -> None:
    """Cost gate, not authentication: stops a public URL spending the owner's API budget."""
    expected = os.environ.get("APP_PASSWORD")
    if not expected or st.session_state.get("authed"):
        return
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state.authed = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


password_gate()

stage = st.session_state.get("stage", "setup")
if stage == "interview":
    interview_screen()
elif stage == "report":
    report_screen()
else:
    setup_screen()
