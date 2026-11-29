from anthropic import Anthropic

from interview_prep_agent.config import settings
from interview_prep_agent.models import Question

client = Anthropic(api_key=settings.anthropic_api_key)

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
    messages=[
        {"role": "user", "content": "Ask one RAG interview question, difficulty 3"}
    ],
)
