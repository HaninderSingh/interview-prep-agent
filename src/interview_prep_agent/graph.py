from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from interview_prep_agent.coach import coach
from interview_prep_agent.evaluator import evaluate_answer
from interview_prep_agent.human import collect_answer
from interview_prep_agent.interviewer import ask_question
from interview_prep_agent.models import Answer, Evaluation, Question
from interview_prep_agent.router import route, should_continue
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
build_interview_graph.add_node("evaluate_answer", evaluate_answer)
build_interview_graph.add_node("collect_answer", collect_answer)
build_interview_graph.add_node("route", route)
build_interview_graph.add_node("coach", coach)

build_interview_graph.add_edge(START, "ask_question")
build_interview_graph.add_edge("ask_question", "collect_answer")
build_interview_graph.add_edge("collect_answer", "evaluate_answer")
build_interview_graph.add_edge("evaluate_answer", "route")
build_interview_graph.add_conditional_edges(
    "route", should_continue, {"continue": "ask_question", "done": "coach"}
)
build_interview_graph.add_edge("coach", END)

serde = JsonPlusSerializer(allowed_msgpack_modules=[Question, Answer, Evaluation])

graph = build_interview_graph.compile(checkpointer=InMemorySaver(serde=serde))
