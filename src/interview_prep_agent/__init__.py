from unittest import result

from interview_prep_agent.evaluator import evaluate_answer
from interview_prep_agent.graph import graph, make_initial_state
from interview_prep_agent.models import Question


def main() -> None:
    state = make_initial_state("test-1")
    state["current_question"] = Question(
        topic="RAG", text="What is chunking?", difficulty=2
    )
    state["current_answer_text"] = (
        "Chunking means splitting documents into smaller pieces before embedding them."
    )
    result = evaluate_answer(state)

    answer = result["answers"][0]
    print(f"Score: {answer.evaluation.score}")
    print(f"Feedback: {answer.evaluation.feedback}")
    print(f"Missed: {answer.evaluation.missed_points}")
