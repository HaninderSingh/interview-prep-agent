import hmac
import os
import tempfile
import time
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
from interview_prep_agent.ocr import OcrError
from interview_prep_agent.retriever import (
    EmptyExtractionError,
    ingest_text,
    load_text,
    load_texts,
)
from voice import dictation, speak_button


@st.cache_resource
def get_graph() -> CompiledStateGraph:
    # The checkpointer lives here so graph state survives Streamlit reruns.
    # It is in-memory: a server restart loses in-flight interviews.
    return build_interview_graph.compile(checkpointer=InMemorySaver(serde=serde))


def session_collection() -> str:
    """One Qdrant collection per browser session; ingest() recreates it unless append=True."""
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


def ingest_notes(files: list[Any], collection: str) -> tuple[int, list[str]]:
    """Ingest each file into one collection. Returns (total chunks, skipped files)."""
    total, skipped = 0, []
    paths = [write_temp(f.getvalue(), Path(f.name).suffix) for f in files]
    names = {path: f.name for path, f in zip(paths, files, strict=True)}
    progress = st.empty()
    started = time.perf_counter()

    def show(done: int, count: int, path: Path) -> None:
        progress.text(f"Reading notes: {done} of {count} done \u00b7 {names[path]}")

    try:
        # Phase 1, in parallel: reading files, which for scans means waiting on OCR.
        texts = load_texts(paths, ocr_fallback=True, on_done=show)
        progress.caption(
            f"Read {len(files)} files in {time.perf_counter() - started:.0f}s"
        )
        # Phase 2, one at a time: embedding is quick and Qdrant's local store is
        # not meant for concurrent writers.
        ingested_any = False
        for path, text in zip(paths, texts, strict=True):
            name = names[path]
            if isinstance(text, EmptyExtractionError):
                skipped.append(f"{name} (no readable text)")
            elif isinstance(text, OcrError):
                skipped.append(f"{name} ({text})")
            elif isinstance(text, Exception):
                raise text
            else:
                # The first good file replaces any stale collection; the rest append.
                total += ingest_text(text, collection, append=ingested_any)
                ingested_any = True
    finally:
        for path in paths:
            path.unlink(missing_ok=True)
    return total, skipped


def notes_summary(n_files: int, skipped: list[str]) -> str:
    summary = f"{n_files - len(skipped)} of {n_files} files ingested"
    if skipped:
        summary += f"; {len(skipped)} skipped: {', '.join(skipped)}"
    return summary


def jd_text_from(jd_file: Any, jd_pasted: str) -> str:
    """Pasted text wins over an uploaded file."""
    if jd_pasted.strip():
        return jd_pasted
    if jd_file is None:
        return ""
    path = write_temp(jd_file.getvalue(), Path(jd_file.name).suffix)
    try:
        return load_text(path, ocr_fallback=True)
    finally:
        path.unlink(missing_ok=True)


def start(
    notes: list[Any], jd_file: Any, jd_pasted: str, role: str, topic: str
) -> bool:
    """Returns False (after showing errors) if no notes file could be ingested."""
    collection = session_collection()
    total, skipped = ingest_notes(notes, collection)
    if total == 0:
        st.error(notes_summary(len(notes), skipped))
        return False

    jd_text = jd_text_from(jd_file, jd_pasted)
    if jd_text:
        spec = extract_job_spec(jd_text)
        role, topics = spec.role, spec.topics
    else:
        topics = [topic]

    st.session_state.notes_report = (len(notes), total, skipped)
    st.session_state.thread_id = uuid.uuid4().hex
    state = make_initial_state(st.session_state.thread_id, role, topics, collection)
    st.session_state.result = get_graph().invoke(state, config())
    st.session_state.stage = "interview"
    st.session_state.answer_n = 0
    return True


def setup_screen() -> None:
    st.title("Interview prep")
    notes = st.file_uploader(
        "Your notes (markdown, text or PDF)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    jd_file_col, jd_text_col = st.columns(2)
    jd_file = jd_file_col.file_uploader(
        "Job description (optional)", type=["md", "txt", "pdf"]
    )
    jd_pasted = jd_text_col.text_area("...or paste it here", height=150)
    has_jd = jd_file is not None or bool(jd_pasted.strip())
    if jd_file is not None and jd_pasted.strip():
        st.caption("Both a file and pasted text were given; using the pasted text.")
    role = topic = ""
    if not has_jd:
        st.caption("No job description? Give a role and a single topic instead.")
        role = st.text_input("Role")
        topic = st.text_input("Topic")

    if st.button("Start", type="primary"):
        if not notes:
            st.error("Upload your notes first.")
        elif not has_jd and not (role.strip() and topic.strip()):
            st.error("Provide a job description, or enter a role and a topic.")
        else:
            try:
                with st.spinner("Preparing your interview..."):
                    started = start(
                        notes, jd_file, jd_pasted, role.strip(), topic.strip()
                    )
            except EmptyExtractionError as e:
                st.error(str(e))  # the JD file, not notes
            else:
                if started:
                    st.rerun()


def interview_screen() -> None:
    result = st.session_state.result
    n_files, chunks, skipped = st.session_state.notes_report
    summary = notes_summary(n_files, skipped)
    if skipped:
        st.warning(f"{summary} ({chunks} chunks)")
    else:
        st.caption(f"{summary} ({chunks} chunks)")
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
        for key in ("stage", "result", "thread_id", "answer_n", "notes_report"):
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
