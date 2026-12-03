from interview_prep_agent.state import InterviewState

QUESTIONS_PER_TOPIC = 3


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

    asked_on_topic = len(
        [a for a in state["answers"] if a.question.topic == state["current_topic"]]
    )

    new_index = state["topic_index"]
    new_topic = state["current_topic"]

    if asked_on_topic >= QUESTIONS_PER_TOPIC:
        new_index = new_index + 1
        if new_index < len(state["topics"]):
            new_topic = state["topics"][new_index]
            new_difficulty = 3

    return {
        "current_difficulty": new_difficulty,
        "topic_index": new_index,
        "current_topic": new_topic,
        "phase": "asking",
    }


def should_continue(state: InterviewState) -> str:
    return "done" if state["topic_index"] >= len(state["topics"]) else "continue"
