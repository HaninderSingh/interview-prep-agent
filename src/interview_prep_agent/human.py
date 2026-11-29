from langgraph.types import interrupt

from interview_prep_agent.state import InterviewState


def collect_answer(state: InterviewState) -> dict:
    question = state["current_question"]
    if question is None:
        raise ValueError("No current question to answer")

    answer_text = interrupt({"question": question.text})
    return {"current_answer_text": answer_text}
