from interview_prep_agent.state import InterviewState

MAX_QUESTIONS = 3


def route(state: InterviewState) -> dict:
    last = state["answers"][-1]
    if last.evaluation is None:
        raise ValueError("Last answer has no evaluation")
    score = last.evaluation.score

    if score >= 7:
        new_difficulty = min(state["current_difficulty"] + 1, 5)
    elif score >= 4:
        new_difficulty = state["current_difficulty"]
    else:
        new_difficulty = max(state["current_difficulty"] - 1, 1)

    return {"current_difficulty": new_difficulty, "phase": "asking"}


def should_continue(state: InterviewState) -> str:
    answers = state["answers"]
    answer_count = len(answers)
    if answer_count >= MAX_QUESTIONS:
        return "done"
    else:
        return "continue"
