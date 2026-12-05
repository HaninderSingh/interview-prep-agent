import re

BANNED_PHRASES = [
    "such as",
    "e.g.",
    "for example",
    "you should use",
    "consider using",
    "the answer is",
    "actual solutions",
]

NON_ANSWER_PHRASES = [
    "you need to",
    "needs to address",
    "try again",
]

NEGATIONS = [
    "didn't",
    "did not",
    "missing",
    "failed to",
    "no discussion",
    "left out",
]

MAX_WORDS = 150
MAX_SENTENCES_FOR_NON_ANSWER = 2
MIN_COMMAS_AFTER_NEGATION = 2


PARENTHETICAL = re.compile(r"\([^)]*,[^)]*\)")
SENTENCE_END = re.compile(r"[.!?]+")


def _commas_after_negation(sentence: str) -> int:
    lowered = sentence.lower()
    positions = [lowered.find(n) for n in NEGATIONS if n in lowered]
    if not positions:
        return 0
    return sentence.count(",", min(positions))


def split_sentences(text: str) -> list[str]:
    return [piece.strip() for piece in SENTENCE_END.split(text) if piece.strip()]


def check_feedback(feedback: str, score: int) -> list[str]:
    """Return the rule violations in one piece of evaluator feedback."""
    violations: list[str] = []
    lowered = feedback.lower()

    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            violations.append(f"banned phrase: {phrase}")

    word_count = len(feedback.split())
    if word_count > MAX_WORDS:
        violations.append(f"too long: {word_count} words")

    for sentence in split_sentences(feedback):
        if PARENTHETICAL.search(sentence) and any(
            negation in sentence.lower() for negation in NEGATIONS
        ):
            violations.append("example list in parentheses after a gap")
        elif _commas_after_negation(sentence) >= MIN_COMMAS_AFTER_NEGATION:
            violations.append("list of alternatives after a gap")

    if score == 1:
        sentence_count = len(split_sentences(feedback))
        if sentence_count > MAX_SENTENCES_FOR_NON_ANSWER:
            violations.append(f"non-answer feedback has {sentence_count} sentences")
        for phrase in NON_ANSWER_PHRASES:
            if phrase in lowered:
                violations.append(f"non-answer coaching: {phrase}")

    return violations
