from pydantic import BaseModel, Field


class Question(BaseModel):
    topic: str
    text: str = Field(max_length=350)
    difficulty: int = Field(default=1, ge=1, le=5)

    def is_hard(self) -> bool:
        return self.difficulty >= 4


class Evaluation(BaseModel):
    score: int = Field(ge=1, le=10)
    feedback: str
    missed_points: list[str] = Field(
        description=(
            "Dimensions of the question the answer did not address. "
            "Phrase each as the gap itself, never as the correct answer — "
            "write 'did not address how output is validated before reaching customers', "
            "not 'should add a validation layer'. "
            "Never name a technique, tool, or solution. "
            "Leave this list empty when the answer does not engage with the "
            "question at all — gibberish, blank, or off-topic. A non-answer has "
            "no identifiable gaps, and the question's own dimensions are not gaps."
        )
    )
    missed_from_notes: list[str] = Field(
        default_factory=list,
        description=(
            "Specific points stated in the reference material that relate to this "
            "question and that the candidate's answer did not cover. Quote or name "
            "the point from the material, not a technique you know of independently. "
            "Empty list only when the reference material does not address this question."
        ),
    )


class Answer(BaseModel):
    question: Question
    answer_text: str
    evaluation: Evaluation | None = None


class LearningPlan(BaseModel):
    topic: str = Field(description="The weak topic this plan is for")
    action_items: list[str] = Field(description="3-5 concrete action items")


class JobSpec(BaseModel):
    role: str = Field(description="The role title, e.g. 'Senior Backend Engineer'")
    topics: list[str] = Field(
        min_length=1, description="4-8 technical topics to interview on"
    )
