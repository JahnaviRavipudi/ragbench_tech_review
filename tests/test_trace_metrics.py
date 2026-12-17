import math

import numpy as np
import pytest

from trace_metrics import (
    auroc_safe,
    classify_example,
    compute_adherence_proxy,
    compute_completeness_proxy,
    compute_retrieval_relevance,
    compute_retrieval_utilization,
    get_ngrams,
    normalize_text,
    rmse,
)


# Retrieval metrics

def test_relevance_is_the_relevant_share_of_what_was_retrieved():
    assert compute_retrieval_relevance(["0a", "0b", "1a", "1b"], {"0a", "1b", "2c"}) == 0.5
    assert compute_retrieval_relevance(["0a"], {"0a"}) == 1.0
    assert compute_retrieval_relevance(["0a"], set()) == 0.0


def test_utilization_counts_retrieved_sentences_the_answer_used():
    assert compute_retrieval_utilization(["0a", "0b", "1a"], {"0b"}) == pytest.approx(1 / 3)
    # Utilized sentences that were never retrieved don't count.
    assert compute_retrieval_utilization(["0a"], {"0b", "1a"}) == 0.0


def test_empty_or_duplicate_retrieval():
    assert compute_retrieval_relevance([], {"0a"}) == 0.0
    assert compute_retrieval_utilization([], {"0a"}) == 0.0
    assert compute_retrieval_relevance(["0a", "0a"], {"0a"}) == 1.0


# Text helpers

def test_normalize_text_strips_punctuation_and_case():
    assert normalize_text("  Hello,   WORLD! It's  ") == "hello world it s"


def test_get_ngrams():
    assert get_ngrams(["a", "b", "c"], 2) == {("a", "b"), ("b", "c")}
    assert get_ngrams(["a"], 2) == set()


# Answer-quality proxies

def test_adherence_is_full_when_answer_is_copied_from_context():
    ctx = ["The Eiffel Tower is in Paris.", "It opened in 1889."]
    assert compute_adherence_proxy("The Eiffel Tower is in Paris", ctx) == pytest.approx(1.0)


def test_adherence_is_zero_for_unrelated_answer():
    assert compute_adherence_proxy("bananas grow quickly", ["The tower is in Paris."]) == 0.0


def test_adherence_rewards_partial_overlap_in_between():
    score = compute_adherence_proxy("the tower is in rome", ["The tower is in Paris."])
    assert 0.0 < score < 1.0


def test_adherence_single_token_and_missing_inputs():
    assert compute_adherence_proxy("Paris", ["in paris"]) == 1.0
    assert compute_adherence_proxy("Rome", ["in paris"]) == 0.0
    assert math.isnan(compute_adherence_proxy("", ["x"]))
    assert math.isnan(compute_adherence_proxy("answer", []))


def test_completeness_is_recall_of_the_reference():
    ref = "paris france"
    assert compute_completeness_proxy("It is in Paris, France.", ref) == 1.0
    # unigram recall 1/2, no bigram match -> 0.5 * 0.5
    assert compute_completeness_proxy("Paris", ref) == pytest.approx(0.25)
    assert math.isnan(compute_completeness_proxy("x", ""))


# Evaluator agreement

def test_rmse_ignores_missing_values():
    assert rmse([0.0, 1.0, np.nan], [0.0, 0.0, 0.5]) == pytest.approx(math.sqrt(0.5))
    assert math.isnan(rmse([np.nan], [1.0]))


def test_auroc_safe():
    assert auroc_safe([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc_safe([0, 1, np.nan], [0.9, 0.1, 0.5]) == 0.0
    assert math.isnan(auroc_safe([1, 1], [0.2, 0.3]))


# Failure modes

@pytest.mark.parametrize(
    "scores, expected",
    [
        ((0.1, 0.9, 0.9, 0.9), "Irrelevant Retrieval"),
        ((0.9, 0.1, 0.9, 0.9), "Context Underutilization"),
        ((0.9, 0.9, 0.9, 0.2), "Hallucination"),
        ((0.9, 0.9, 0.2, 0.9), "Incomplete Answer"),
        ((0.9, 0.9, 0.9, 0.9), "Adequate"),
        # The earliest failing stage wins.
        ((0.1, 0.1, 0.1, 0.1), "Irrelevant Retrieval"),
        ((0.9, 0.9, 0.2, 0.2), "Hallucination"),
        # Thresholds are strict: exactly on the line passes.
        ((0.3, 0.3, 0.5, 0.5), "Adequate"),
    ],
)
def test_classify_example(scores, expected):
    r, u, c, a = scores
    assert classify_example(r, u, c, a) == expected


def test_classify_example_skips_missing_scores():
    assert classify_example(0.9, np.nan, 0.9, 0.9) is None
    assert classify_example(0.9, 0.9, 0.9, None) is None
