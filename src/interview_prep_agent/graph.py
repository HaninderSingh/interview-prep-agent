from langgraph.graph import END, START, StateGraph

from interview_prep_agent.state import InterviewState


def make_initial_state(session_id: str) -> InterviewState:
    return InterviewState(
        session_id=session_id,
        user_skills=[],
        jd_requirements={},
        topics=[],
        current_topic="",
        questions=[],
        answers=[],
        scores={},
        current_index=0,
        current_difficulty=1,
        phase="asking",
        retrieved_context=[],
        strong_topics=[],
        weak_topics=[],
        learning_plan=None,
    )


def advance_index(state: InterviewState) -> dict:
    return {"current_index": state["current_index"] + 1}


build_interview_graph = StateGraph(InterviewState)
build_interview_graph.add_node("advance_index", advance_index)
build_interview_graph.add_edge(START, "advance_index")
build_interview_graph.add_edge("advance_index", END)

graph = build_interview_graph.compile()
