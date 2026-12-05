from typing import Literal, TypedDict

from interview_prep_agent.models import Answer, Question


class InterviewState(TypedDict):
    session_id: str
    current_topic: str
    topics: list[str]
    topic_index: int
    current_question: Question | None
    current_answer_text: str
    answers: list[Answer]
    current_difficulty: int
    phase: Literal["asking", "evaluating", "routing", "coaching", "done"]
    retrieved_context: list[str]
    evaluation_context: list[str]
    strong_topics: list[str]
    weak_topics: list[str]
    learning_plan: dict[str, list[str]] | None
    role: str
    collection: str
