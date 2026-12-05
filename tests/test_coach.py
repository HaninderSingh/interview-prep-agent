from interview_prep_agent.coach import classify_topics, pick_focus_topics


def test_single_outlier_does_not_make_topic_weak() -> None:
    weak, strong = classify_topics({"RAG": [7, 9, 1]})
    assert strong == ["RAG"]
    assert weak == []


def test_single_good_answer_does_not_make_topic_strong() -> None:
    weak, strong = classify_topics({"RAG": [1, 2, 9]})
    assert weak == ["RAG"]
    assert strong == []


def test_score_at_threshold_counts_as_strong() -> None:
    weak, strong = classify_topics({"RAG": [6, 6, 6]})
    assert strong == ["RAG"]
    assert weak == []


def test_all_low_scores_make_topic_weak() -> None:
    weak, strong = classify_topics({"RAG": [1, 1, 1]})
    assert weak == ["RAG"]
    assert strong == []


def test_topics_are_classified_independently() -> None:
    weak, strong = classify_topics({"RAG": [8, 9, 7], "Agents": [2, 1, 3]})
    assert strong == ["RAG"]
    assert weak == ["Agents"]


def test_focus_topics_are_sorted_weakest_first() -> None:
    by_topic = {"A": [5, 5, 5], "B": [1, 1, 1], "C": [3, 3, 3]}
    assert pick_focus_topics(by_topic, ["A", "B", "C"]) == ["B", "C", "A"]


def test_focus_topics_are_capped_at_the_limit() -> None:
    by_topic = {"A": [5], "B": [1], "C": [3], "D": [2]}
    assert pick_focus_topics(by_topic, ["A", "B", "C", "D"]) == ["B", "D", "C"]


def test_fewer_weak_topics_than_the_limit_returns_all() -> None:
    by_topic = {"A": [4], "B": [2]}
    assert pick_focus_topics(by_topic, ["A", "B"]) == ["B", "A"]


def test_tied_medians_keep_their_original_order() -> None:
    by_topic = {"A": [3], "B": [3], "C": [3], "D": [1]}
    assert pick_focus_topics(by_topic, ["A", "B", "C", "D"]) == ["D", "A", "B"]


def test_evidence_free_topic_is_skipped_for_the_next_weakest() -> None:
    by_topic = {"A": [1], "B": [2], "C": [3], "D": [4]}
    weak = ["A", "B", "C", "D"]
    focus = pick_focus_topics(by_topic, weak, topics_with_evidence={"B", "C", "D"})
    assert focus == ["B", "C", "D"]
    assert "A" in weak


def test_evidence_free_topic_still_counts_as_weak() -> None:
    by_topic = {"A": [1, 1], "B": [2]}
    weak, _ = classify_topics(by_topic)
    assert "A" in weak
    assert pick_focus_topics(by_topic, weak, topics_with_evidence={"B"}) == ["B"]
