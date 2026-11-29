from pydantic import BaseModel, Field


class Question(BaseModel):
    topic: str
    text: str
    difficulty: int = Field(default=1, ge=1, le=5)

    def is_hard(self) -> bool:
        return self.difficulty >= 4


class Evaluation(BaseModel):
    score: int = Field(ge=1, le=10)
    feedback: str
    missed_points: list[str]


class Answer(BaseModel):
    question: Question
    answer_text: str
    evaluation: Evaluation | None = None
