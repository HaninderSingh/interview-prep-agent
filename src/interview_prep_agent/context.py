from interview_prep_agent.retriever import retrieve
from interview_prep_agent.state import InterviewState


def retrieve_context(state: InterviewState) -> dict:
    chunks = retrieve(state["current_topic"])
    return {"retrieved_context": chunks}
