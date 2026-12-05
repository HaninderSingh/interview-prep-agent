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
- Do not invent specifics that are not in the input: no counts of sources or papers, no years of experience, no named people, tools, or datasets, no example values. If a quantity or example is needed, tell the candidate to choose it themselves.
- Never give the candidate the answer to the question they missed. An action item states what to produce, never what the answer is. Do not explain the concept, define it, or describe how or why it works — not in the sentence, not in a parenthetical, not in a list of "what it should cover". Name the subject and the deliverable only; the candidate supplies the content.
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

    missed_by_topic: dict[str, list[str]] = {}
    notes_by_topic: dict[str, list[str]] = {}
    for ans in state["answers"]:
        if ans.evaluation is None:
            continue
        topic = ans.question.topic
        missed_by_topic.setdefault(topic, []).extend(ans.evaluation.missed_points)
        notes_by_topic.setdefault(topic, []).extend(ans.evaluation.missed_from_notes)

    topics_with_evidence = {
        t for t in by_topic if missed_by_topic.get(t) or notes_by_topic.get(t)
    }

    focus_topics = pick_focus_topics(by_topic, weak_topics, topics_with_evidence)
    for topic in focus_topics:
        topic_missed = missed_by_topic.get(topic, [])
        notes_missed = notes_by_topic.get(topic, [])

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
    topics_with_evidence: set[str] | None = None,
    limit: int = FOCUS_TOPIC_LIMIT,
) -> list[str]:
    """Weakest-first topics to build plans for.

    Topics without evidence (no missed points, no missed notes) are skipped so
    the next-weakest topic that has evidence takes the slot. They stay in
    weak_topics; they just have nothing to ground a plan in.
    """
    candidates = [
        t
        for t in weak_topics
        if topics_with_evidence is None or t in topics_with_evidence
    ]
    topic_medians = {topic: median(by_topic[topic]) for topic in candidates}
    return sorted(candidates, key=lambda t: topic_medians[t])[:limit]
