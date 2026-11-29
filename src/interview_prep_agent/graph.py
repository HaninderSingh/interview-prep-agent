from langgraph.graph import END, START, StateGraph

from interview_prep_agent.interviewer import ask_question
from interview_prep_agent.state import InterviewState


def make_initial_state(session_id: str) -> InterviewState:
    return InterviewState(
        session_id=session_id,
        user_skills=[],
        jd_requirements={},
        topics=[],
        current_topic="",
        current_question=None,
        current_answer_text="",
        answers=[],
        current_index=0,
        current_difficulty=3,
        phase="asking",
        retrieved_context=[],
        strong_topics=[],
        weak_topics=[],
        learning_plan=None,
    )


build_interview_graph = StateGraph(InterviewState)
build_interview_graph.add_node("ask_question", ask_question)
build_interview_graph.add_edge(START, "ask_question")
build_interview_graph.add_edge("ask_question", END)

graph = build_interview_graph.compile()
