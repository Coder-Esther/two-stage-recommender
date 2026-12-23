"""Scores shared by every stage, so all models are judged in the same way."""

import math

import numpy as np


def recall_at_k(recommended, relevant, k):
    """Share of the relevant items that appear in the first k recommendations."""
    return len(relevant.intersection(recommended[:k])) / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    """Like recall, but a hit near the top is worth more. 1.0 is a perfect order."""
    gained = sum(
        1 / math.log2(position + 2)  # +2 because positions start at 0 and log2(1) is 0
        for position, item in enumerate(recommended[:k])
        if item in relevant
    )
    # The best possible list puts every relevant item first.
    best = sum(1 / math.log2(position + 2) for position in range(min(len(relevant), k)))
    return gained / best


METRICS = {
    "Recall@10": lambda recommended, relevant: recall_at_k(recommended, relevant, 10),
    "Recall@100": lambda recommended, relevant: recall_at_k(recommended, relevant, 100),
    "NDCG@10": lambda recommended, relevant: ndcg_at_k(recommended, relevant, 10),
}


def score_users(recommendations, truth):
    """One score per user, in the order of truth, so two models can be compared user by user.

    recommendations: {user: [item, ...]} with the best item first
    truth: {user: {item, ...}}
    """
    return {
        name: np.array([metric(recommendations[user], items) for user, items in truth.items()])
        for name, metric in METRICS.items()
    }


def confidence_interval(values, samples=2000, seed=0):
    """95% range for the mean, from a bootstrap over users.

    A bootstrap redraws the users many times and watches how far the mean moves.
    Most users share a few values (mainly 0), so we draw how often each distinct
    value appears. It is the same bootstrap, but much faster.
    """
    distinct, counts = np.unique(values, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(values), counts / len(values), size=samples)
    means = draws @ distinct / len(values)
    return tuple(np.quantile(means, [0.025, 0.975]))


def coverage(recommendations, catalogue_size, k):
    """Share of the catalogue that is shown to at least one user."""
    shown = {item for items in recommendations.values() for item in items[:k]}
    return len(shown) / catalogue_size
