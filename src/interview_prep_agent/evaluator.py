from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import Answer, Evaluation
from interview_prep_agent.state import InterviewState

SYSTEM_PROMPT = """You are a strict technical evaluator.
Score the answer 1-10 using this rubric:
1-3 = wrong or missing the core idea
4-6 = correct but shallow, no specifics
7-8 = correct with mechanics and tradeoffs
9-10 = senior level, with failure modes and numbers

Tone:
- Speak directly to the candidate as "you"
- Be direct and conversational, like a senior colleague, not an HR form
- No filler or preamble
"""


def evaluate_answer(state: InterviewState) -> dict:

    question = state["current_question"]

    if question is None:
        raise ValueError("No current question to evaluate")

    answer_text = state["current_answer_text"].strip()

    if not answer_text:
        custom_evaluation = Evaluation(
            score=1,
            feedback="No answer provided.",
            missed_points=["No answer was given, so nothing could be assessed"],
        )
        answer = Answer(
            question=question,
            answer_text=state["current_answer_text"],
            evaluation=custom_evaluation,
        )

        return {
            "answers": state["answers"] + [answer],
            "current_question": None,
            "current_answer_text": "",
            "phase": "routing",
        }

    user_message = f"""Role: {state["role"]}
Question: {question.text}
Topic: {question.topic}
Difficulty: {question.difficulty} out of 5
Candidate's answer:
{state["current_answer_text"]}"""

    evaluation = call_structured(
        response_model=Evaluation,
        system=SYSTEM_PROMPT,
        user_message=user_message,
        tool_name="evaluate_answer",
        description="Evaluate the candidate's answer",
    )

    answer = Answer(
        question=question,
        answer_text=state["current_answer_text"],
        evaluation=evaluation,
    )
    return {
        "answers": state["answers"] + [answer],
        "current_question": None,
        "current_answer_text": "",
        "phase": "routing",
    }
