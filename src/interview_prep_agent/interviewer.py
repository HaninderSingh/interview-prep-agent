from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import Question
from interview_prep_agent.state import InterviewState

SYSTEM_PROMPT = """You are a senior conducting a technical interview.

Difficulty rubric:
1 = definition level, beginner
2 = basic mechanics or process
3 = tradeoffs or comparison between two approaches
4 = applied problem solving with concrete specifics
5 = open-ended judgment under real constraints

Rules:
- Base the question on the reference material when it is relevant; ignore it if it is not
- Ask exactly one question
- Do not preface the question with the domain or topic name

Tone:
- Speak directly to the candidate as "you"
- Be direct and conversational, like a senior colleague, not an HR form
- No filler or preamble
"""


def ask_question(state: InterviewState) -> dict:
    asked = [a.question.text for a in state["answers"]]
    asked_text = "\n".join(f"- {q}" for q in asked) if asked else "none yet"

    context_text = "\n\n".join(state["retrieved_context"]) or "none available"

    user_message = f"""Role: {state["role"]}

Topic: {state["current_topic"]}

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

    question.topic = state["current_topic"]

    return {
        "current_question": question,
        "phase": "evaluating",
    }
