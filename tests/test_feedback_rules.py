from interview_prep_agent.feedback_rules import check_feedback


def test_clean_feedback_has_no_violations() -> None:
    feedback = "You identified the core tradeoff but did not address how the output is validated."
    assert check_feedback(feedback, 7) == []


def test_example_list_in_parentheses_is_flagged() -> None:
    feedback = (
        "You did not address validation (schema checks, a classifier, or a rule layer)."
    )
    assert "example list in parentheses after a gap" in check_feedback(feedback, 5)


def test_banned_phrase_is_flagged() -> None:
    violations = check_feedback("You should use a reranker here.", 4)
    assert any("you should use" in v for v in violations)


def test_long_feedback_is_flagged() -> None:
    violations = check_feedback("word " * 200, 7)
    assert any("too long" in v for v in violations)


def test_non_answer_feedback_must_be_short() -> None:
    feedback = (
        "No answer was given. The response is gibberish. "
        "You need to address the metrics. Try again."
    )
    assert any("sentences" in v for v in check_feedback(feedback, 1))


def test_parenthetical_summary_of_the_answer_is_not_flagged() -> None:
    feedback = (
        "Your empirical approach (fixing queries, measuring hit rate) is senior-level."
    )
    assert check_feedback(feedback, 9) == []


def test_coaching_phrases_are_only_flagged_on_non_answers() -> None:
    feedback = "You need to think about what breaks at each extreme."
    assert check_feedback(feedback, 3) == []
    assert any("non-answer coaching" in v for v in check_feedback(feedback, 1))


def test_list_of_alternatives_after_a_gap_is_flagged() -> None:
    feedback = (
        "You didn't explore the mechanism enough to distinguish whether this is "
        "about capacity, attention distribution, or instruction following."
    )
    assert any("list of alternatives" in v for v in check_feedback(feedback, 7))


def test_commas_before_a_negation_are_not_flagged() -> None:
    feedback = (
        "You identified the tradeoff, named the failure mode, and gave a diagnostic, "
        "but you did not quantify it."
    )
    assert check_feedback(feedback, 8) == []
