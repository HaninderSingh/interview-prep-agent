from anthropic import Anthropic
from anthropic.types import ToolUseBlock
from pydantic import BaseModel

from interview_prep_agent.config import settings

client = Anthropic(api_key=settings.anthropic_api_key)


def call_structured[T: BaseModel](
    response_model: type[T],
    system: str,
    user_message: str,
    tool_name: str,
    description: str,
    max_tokens: int = 2048,
) -> T:
    response = client.messages.create(
        model=settings.model,
        max_tokens=max_tokens,
        system=system,
        tools=[
            {
                "name": tool_name,
                "description": description,
                "input_schema": response_model.model_json_schema(),
            }
        ],
        tool_choice={"type": "tool", "name": tool_name},
        messages=[{"role": "user", "content": user_message}],
    )

    if response.stop_reason == "max_tokens":
        raise RuntimeError(
            f"Response truncated at max_tokens={max_tokens} for tool '{tool_name}'. Increase max_tokens."
        )

    block = response.content[0]

    if not isinstance(block, ToolUseBlock):
        raise TypeError(f"Expected tool_use, got {block.type}")

    return response_model.model_validate(block.input)
