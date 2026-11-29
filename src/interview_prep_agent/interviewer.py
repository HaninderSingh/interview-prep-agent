from anthropic.types import ToolUseBlock

from interview_prep_agent.config import settings
from interview_prep_agent.llm import client
from interview_prep_agent.models import Question
from interview_prep_agent.state import InterviewState


def ask_question(state: InterviewState) -> dict:
    prompt = f"Ask one {state['current_difficulty']} interview question about {state['current_topic']}"

    response = client.messages.create(
        model=settings.model,
        max_tokens=1024,
        tools=[
            {
                "name": "ask_question",
                "description": "Ask one interview question",
                "input_schema": Question.model_json_schema(),
            }
        ],
        tool_choice={"type": "tool", "name": "ask_question"},
        messages=[{"role": "user", "content": prompt}],
    )

    block = response.content[0]
    if not isinstance(block, ToolUseBlock):
        raise TypeError(f"Expected tool_use, got {block.type}")

    question = Question.model_validate(block.input)

    return {
        "questions": state["questions"] + [question],
        "phase": "evaluating",
    }
