from typing import Any

from interview_prep_agent.evaluator import evaluate_answer
from interview_prep_agent.models import Question


def test_blank_answer_scores_one_with_no_missed_points() -> None:
    state: Any = {
        "current_question": Question(topic="RAG", text="What is RAG?"),
        "current_answer_text": "   ",
        "answers": [],
    }
    evaluation = evaluate_answer(state)["answers"][0].evaluation
    assert evaluation.score == 1
    assert evaluation.feedback == "No answer provided."
    assert evaluation.missed_points == []
