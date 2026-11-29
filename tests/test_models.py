import pytest
from pydantic import ValidationError

from interview_prep_agent.models import Question


def test_question_is_hard() -> None:
    q = Question(topic="RAG", text="?", difficulty=5)
    assert q.is_hard() is True


def test_question_is_not_hard() -> None:
    q = Question(topic="RAG", text="?", difficulty=2)
    assert q.is_hard() is False


def test_question_validation() -> None:
    with pytest.raises(ValidationError):
        Question(topic="RAG", text="?", difficulty=99)
