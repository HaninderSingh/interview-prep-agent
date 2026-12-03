from interview_prep_agent.coach import classify_topics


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