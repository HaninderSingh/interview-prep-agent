from typing import Literal, TypedDict


class InterviewState(TypedDict):
    topic: str
    questions: list[str]
    answers: list[str]
    current_index: int
    phase: Literal["asking", "evaluating", "done"]
