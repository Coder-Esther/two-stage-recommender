"""Check the metrics against answers worked out by hand."""

import math

import numpy as np
import pytest

from metrics import confidence_interval, coverage, ndcg_at_k, recall_at_k, score_users


def test_recall_counts_only_the_first_k():
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "c"}, 3) == 1.0
    assert recall_at_k(["a"], {"z"}, 1) == 0.0


def test_ndcg_rewards_a_higher_position():
    assert ndcg_at_k(["a", "b"], {"a"}, 2) == 1.0
    # A hit in second place earns 1 / log2(3).
    assert ndcg_at_k(["b", "a"], {"a"}, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_is_perfect_when_there_are_more_relevant_items_than_places():
    assert ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2) == 1.0


def test_users_are_averaged_equally():
    scores = score_users({"u": ["a"], "v": ["a"]}, {"u": {"a"}, "v": {"b", "c", "d"}})
    assert scores["Recall@10"].tolist() == [1.0, 0.0]


def test_confidence_interval_matches_the_textbook_formula():
    values = np.array([1.0] * 100 + [0.0] * 900)
    low, high = confidence_interval(values, samples=20000)
    margin = 1.96 * values.std() / math.sqrt(len(values))
    assert low == pytest.approx(0.1 - margin, abs=0.002)
    assert high == pytest.approx(0.1 + margin, abs=0.002)


def test_coverage():
    assert coverage({"u": ["a", "b"], "v": ["a", "c"]}, catalogue_size=4, k=1) == 0.25
    assert coverage({"u": ["a", "b"], "v": ["a", "c"]}, catalogue_size=4, k=2) == 0.75
