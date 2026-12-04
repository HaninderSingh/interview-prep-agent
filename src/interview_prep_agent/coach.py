from statistics import median

from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import Answer, LearningPlan
from interview_prep_agent.state import InterviewState

WEAK_THRESHOLD = 6
FOCUS_TOPIC_LIMIT = 3

SYSTEM_PROMPT = """
You are an expert interview coach.
Analyze the candidate's weak topics, scores, and missed points from their mock interview.

For each weak topic, give 3-5 concrete action items.
Each item must name a specific concept, technique, or thing to build. No vague advice like "study more" or "practice regularly".

Rules:
- Do not invent specific numbers, thresholds, latencies, costs, or benchmarks. If an action item involves defining or measuring a threshold, tell the candidate to derive it from their own system; do not supply a figure.
- Ground every action item in what this candidate actually missed in their answers. Do not add generic study advice for the topic.
- Each action item must have a concrete finishable output — a written comparison, a working prototype, a documented decision. Avoid "understand X" or "learn about Y".

Tone:
- Speak directly to the candidate as "you"
- Be direct and conversational, like a senior colleague, not an HR form
- No filler or preamble
""".strip()


def coach(state: InterviewState) -> dict:
    by_topic = group_scores_by_topic(state["answers"])
    weak_topics, strong_topics = classify_topics(by_topic)

    plan: dict[str, list[str]] = {}

    focus_topics = pick_focus_topics(by_topic, weak_topics)
    for topic in focus_topics:
        topic_missed: list[str] = []
        notes_missed: list[str] = []
        for ans in state["answers"]:
            if ans.question.topic == topic and ans.evaluation is not None:
                topic_missed.extend(ans.evaluation.missed_points)
                notes_missed.extend(ans.evaluation.missed_from_notes)

        user_message = f"""Role: {state["role"]}
Weak Topics: {topic}
Scores by Topic: {by_topic[topic]}
Missed Points: {topic_missed}
Points From Their Notes Not Covered: {notes_missed}"""

        topic_plan = call_structured(
            response_model=LearningPlan,
            system=SYSTEM_PROMPT,
            user_message=user_message,
            tool_name="build_learning_plan",
            description="Build a study plan for one weak topic",
        )

        plan[topic] = topic_plan.action_items

    return {
        "strong_topics": strong_topics,
        "weak_topics": weak_topics,
        "learning_plan": plan,
        "phase": "done",
    }


def group_scores_by_topic(answers: list[Answer]) -> dict[str, list[int]]:
    by_topic: dict[str, list[int]] = {}
    for answer in answers:
        if answer.evaluation is None:
            raise ValueError("Answer has no evaluation")
        by_topic.setdefault(answer.question.topic, []).append(answer.evaluation.score)

    return by_topic


def classify_topics(by_topic: dict[str, list[int]]) -> tuple[list[str], list[str]]:
    weak_topics: list[str] = [
        topic
        for topic, scores in by_topic.items()
        if scores and (median(scores)) < WEAK_THRESHOLD
    ]

    strong_topics: list[str] = [
        topic
        for topic, scores in by_topic.items()
        if scores and (median(scores)) >= WEAK_THRESHOLD
    ]

    return weak_topics, strong_topics


def pick_focus_topics(
    by_topic: dict[str, list[int]],
    weak_topics: list[str],
    limit: int = FOCUS_TOPIC_LIMIT,
) -> list[str]:
    topic_medians = {topic: median(by_topic[topic]) for topic in weak_topics}
    return sorted(weak_topics, key=lambda t: topic_medians[t])[:limit]
