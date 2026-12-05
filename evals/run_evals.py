"""Run the evaluator against fixed cases. Costs one API call per case."""

from dataclasses import dataclass, field

from interview_prep_agent.evaluator import evaluate_answer
from interview_prep_agent.feedback_rules import check_feedback
from interview_prep_agent.graph import make_initial_state
from interview_prep_agent.models import Question

TOPIC = "Retrieval-Augmented Generation"

CONTEXT = [
    (
        "3. RAG > Important RAG concepts\n\n"
        "- Chunk size: Amount of text in each chunk.\n"
        "- Overlap: Shared text between adjacent chunks.\n"
        "- Reranking: Improves the relevance of retrieved results.\n"
        "- Hybrid search: Combines dense and sparse retrieval."
    ),
    (
        "9. Evaluation and Hallucination Control\n\n"
        "| Faithfulness | Whether answers are supported by retrieved context |\n"
        "| Context precision | Whether retrieved context is relevant |\n"
        "| Context recall | Whether necessary information was retrieved |"
    ),
]


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    answer: str
    min_score: int
    max_score: int
    context: list[str] = field(default_factory=lambda: list(CONTEXT))


CASES = [
    EvalCase(
        name="gibberish",
        question="Why is reranking needed when retrieval already ranks by similarity?",
        answer="asdkjf alskdjf lkajsdf",
        min_score=1,
        max_score=1,
    ),
    EvalCase(
        name="empty",
        question="Why is reranking needed when retrieval already ranks by similarity?",
        answer="",
        min_score=1,
        max_score=1,
    ),
    EvalCase(
        name="off topic",
        question="Why is reranking needed when retrieval already ranks by similarity?",
        answer="I think the Indian batting lineup looks strong this season.",
        min_score=1,
        max_score=1,
    ),
    EvalCase(
        name="thin but correct",
        question="How do you choose chunk size, and what breaks at each extreme?",
        answer=(
            "Smaller chunks give better precision and larger chunks keep more context, "
            "so you pick based on which one your queries need."
        ),
        min_score=1,
        max_score=5,
    ),
    EvalCase(
        name="complete senior answer",
        question="How do you choose chunk size, and what breaks at each extreme?",
        answer=(
            "Chunk size trades retrieval precision against the coherence of what reaches "
            "the model. Large chunks pack several distinct concepts into one vector, so no "
            "query can separate them and the top hit is whichever concept happens to "
            "dominate the embedding. Small chunks separate concepts but start and end "
            "mid-sentence, and a fragment without its heading loses the subject it belongs "
            "to, which shows up as a chunk that is topically right and semantically useless.\n\n"
            "I would not pick a number from a blog post. I would fix a set of queries whose "
            "correct chunk I know, then measure whether that chunk lands in the top three at "
            "250, 350 and 500, and look at where the chunk boundaries fall at each size. "
            "Prefixing each chunk with its heading path changes the answer, because context "
            "then travels with the fragment and smaller sizes stop being as costly.\n\n"
            "The failure mode I watch for is a corpus of dense bulleted lists, where one "
            "chunk holds six concepts and retrieval looks fine on precision while the "
            "specific fact the user asked about is never separable."
        ),
        min_score=8,
        max_score=10,
    ),
    EvalCase(
        name="misses the key explanation",
        question=(
            "Your context precision is high but answer relevance is low. "
            "What explains the disconnect, and what would you investigate first?"
        ),
        answer=(
            "High precision means retrieval is fine, so the problem is in generation. "
            "I would look at the prompt first, because a vague instruction makes the model "
            "summarise the context instead of answering the question, and a summary of "
            "relevant material scores badly on answer relevance. I would also check where "
            "the question sits relative to the context in the prompt."
        ),
        min_score=1,
        max_score=6,
    ),
]


def run_case(case: EvalCase) -> tuple[bool, int, list[str], str]:
    state = make_initial_state("eval", "AI Engineer", [TOPIC])
    state["current_question"] = Question(topic=TOPIC, text=case.question, difficulty=3)
    state["current_answer_text"] = case.answer
    state["evaluation_context"] = case.context

    result = evaluate_answer(state)
    evaluation = result["answers"][-1].evaluation
    if evaluation is None:
        raise RuntimeError(f"{case.name}: no evaluation returned")

    in_range = case.min_score <= evaluation.score <= case.max_score
    violations = check_feedback(evaluation.feedback, evaluation.score)
    return in_range, evaluation.score, violations, evaluation.feedback


def main() -> None:
    clean_count = 0
    for case in CASES:
        in_range, score, violations, feedback = run_case(case)
        clean = in_range and not violations
        if clean:
            clean_count += 1
        score_mark = "ok" if in_range else "SCORE"
        rule_mark = "ok" if not violations else "RULE"
        print(
            f"{score_mark:<6}{rule_mark:<6}{case.name:<28}"
            f"expected {case.min_score}-{case.max_score}, got {score}"
        )
        for violation in violations:
            print(f"            rule: {violation}")
        if violations:
            print(f"            feedback: {feedback}")

    print(f"\n{clean_count}/{len(CASES)} clean")


if __name__ == "__main__":
    main()
