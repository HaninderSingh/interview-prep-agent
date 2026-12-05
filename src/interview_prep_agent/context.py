from interview_prep_agent.retriever import retrieve
from interview_prep_agent.state import InterviewState


def retrieve_context(state: InterviewState) -> dict:
    chunks = retrieve(state["current_topic"], collection=state["collection"])
    return {"retrieved_context": chunks}


def retrieve_evaluation_context(state: InterviewState) -> dict:
    question = state["current_question"]
    if question is None:
        raise ValueError("No current question to retrieve context for")
    chunks = retrieve(
        f"{state['current_topic']}\n{question.text}", collection=state["collection"]
    )
    return {"evaluation_context": chunks}
