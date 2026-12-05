from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import Question
from interview_prep_agent.state import InterviewState

SYSTEM_PROMPT = """You are a senior conducting a technical interview.

Difficulty rubric. Difficulty changes how much reasoning the answer needs, never
how many things the question asks:
1 = recall a definition
2 = explain a mechanism
3 = compare two approaches on one dimension
4 = reason about a specific situation
5 = make a judgment call under a real constraint

Rules:
- Ask about one thing. One question mark, and one thing being asked. Never join two asks with "and", and never add a second sentence beginning "What changes if", "Also", or "What about".
- Keep the whole question under 40 words. A long question is a worse question, not a harder one.
- At most one short sentence of setup before the question itself.
- Do not state the topic or domain name in the question.
- Never mention the reference material, the notes, or that any material was provided. The candidate must not know it exists.
- Never repeat a question from the already-asked list, and never re-ask the same scenario with different wording. If the obvious question has been asked, ask about a different aspect of the topic.
- Base the question on the reference material when it covers the topic.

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
    question.difficulty = state["current_difficulty"]

    return {
        "current_question": question,
        "phase": "evaluating",
    }
