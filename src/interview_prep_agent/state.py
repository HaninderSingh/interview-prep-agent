from typing import Literal, TypedDict


class InterviewState(TypedDict):
    session_id: str
    user_skills: list[str]
    jd_requirements: dict[str, str]
    topics: list[str]
    current_topic: str
    questions: list[str]
    answers: list[str]
    scores: dict[str, list[int]]
    current_index: int
    current_difficulty: int
    phase: Literal["asking", "evaluating", "routing", "coaching", "done"]
    retrieved_context: list[str]
    strong_topics: list[str]
    weak_topics: list[str]
    learning_plan: dict[str, list[str]] | None
