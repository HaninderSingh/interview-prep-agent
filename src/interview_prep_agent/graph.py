from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from interview_prep_agent.coach import coach
from interview_prep_agent.context import retrieve_context, retrieve_evaluation_context
from interview_prep_agent.evaluator import evaluate_answer
from interview_prep_agent.human import collect_answer
from interview_prep_agent.interviewer import ask_question
from interview_prep_agent.models import Answer, Evaluation, Question
from interview_prep_agent.router import route, should_continue
from interview_prep_agent.state import InterviewState


def make_initial_state(
    session_id: str, role: str, topics: list[str], collection: str = "notes"
) -> InterviewState:
    return InterviewState(
        session_id=session_id,
        current_question=None,
        current_answer_text="",
        answers=[],
        current_difficulty=3,
        phase="asking",
        retrieved_context=[],
        evaluation_context=[],
        strong_topics=[],
        weak_topics=[],
        learning_plan=None,
        current_topic=topics[0],
        topics=topics,
        topic_index=0,
        role=role,
        collection=collection,
    )


build_interview_graph = StateGraph(InterviewState)
build_interview_graph.add_node("ask_question", ask_question)
build_interview_graph.add_node("evaluate_answer", evaluate_answer)
build_interview_graph.add_node("collect_answer", collect_answer)
build_interview_graph.add_node("route", route)
build_interview_graph.add_node("coach", coach)
build_interview_graph.add_node("retrieve_context", retrieve_context)
build_interview_graph.add_node(
    "retrieve_evaluation_context", retrieve_evaluation_context
)


build_interview_graph.add_edge(START, "retrieve_context")
build_interview_graph.add_edge("retrieve_context", "ask_question")
build_interview_graph.add_edge("ask_question", "collect_answer")
build_interview_graph.add_edge("collect_answer", "retrieve_evaluation_context")
build_interview_graph.add_edge("retrieve_evaluation_context", "evaluate_answer")
build_interview_graph.add_edge("evaluate_answer", "route")
build_interview_graph.add_conditional_edges(
    "route", should_continue, {"continue": "retrieve_context", "done": "coach"}
)
build_interview_graph.add_edge("coach", END)

serde = JsonPlusSerializer(allowed_msgpack_modules=[Question, Answer, Evaluation])

graph = build_interview_graph.compile(checkpointer=InMemorySaver(serde=serde))
