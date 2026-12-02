from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import Question
from interview_prep_agent.state import InterviewState

SYSTEM_PROMPT = """You are a senior engineer conducting a technical interview
for an AI/GenAI engineer role.

Difficulty rubric:
1 = definition level, fresher
2 = basic mechanics
3 = tradeoffs between two approaches
4 = debugging a real failure scenario with specifics
5 = system design under constraints (scale, latency, cost)

Rules:
- Base the question on the reference material when it is relevant; ignore it if it is not
- Ask exactly one question.
"""


def ask_question(state: InterviewState) -> dict:
    asked = [a.question.text for a in state["answers"]]
    asked_text = "\n".join(f"- {q}" for q in asked) if asked else "none yet"

    context_text = "\n\n".join(state["retrieved_context"]) or "none available"

    user_message = f"""Topic: {state["current_topic"]}

Difficulty: {state["current_difficulty"]} out of 5

Already asked (do not repeat these):
{asked_text}

Reference material: 
{context_text}

Ask one question now.
"""

    question = call_structured(
        response_model=Question,
        system=SYSTEM_PROMPT,
        user_message=user_message,
        tool_name="ask_question",
        description="Ask one interview question",
    )

    return {
        "current_question": question,
        "phase": "evaluating",
    }
