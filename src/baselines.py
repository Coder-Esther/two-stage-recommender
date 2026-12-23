"""Score four simple recommenders on the validation split.

Usage: .venv\\Scripts\\python.exe src\\baselines.py All_Beauty

The test split is never read here. It is saved for stage 5.
"""

import argparse
from collections import defaultdict

import duckdb
import numpy as np

from metrics import confidence_interval, coverage, score_users
from pipeline import warehouse_path

LIST_LENGTH = 100
WINDOWS = [30, 90, 180, 365]  # days of training data that count as "recent"
POSITIVE_RATING = 4  # 4 and 5 stars count as "the user liked it"
GROUPS = [
    "all",
    "known user, known item",
    "known user, new item",
    "new user, known item",
    "new user, new item",
]


def connect(path):
    """Open the warehouse with a `train` table, the only interactions a model may read."""
    con = duckdb.connect(str(path), read_only=True)
    con.execute("""
        CREATE TEMP TABLE train AS
        SELECT user_id, item_id, reviewed_at, rating
        FROM warehouse.fact_interactions
        WHERE split = 'train'
    """)
    return con


def load_truth(con):
    """What each validation user went on to like: {group: {user: {item, ...}}}.

    New items stay in as misses, because a real system would face them too.
    """
    rows = con.execute("""
        SELECT
            user_id,
            item_id,
            CASE WHEN u.first_split = 'train' THEN 'known user, ' ELSE 'new user, ' END
            || CASE WHEN i.first_split = 'train' THEN 'known item' ELSE 'new item' END
        FROM warehouse.fact_interactions
        JOIN warehouse.dim_users u USING (user_id)
        JOIN warehouse.dim_items i USING (item_id)
        WHERE split = 'val' AND rating >= ?
        ORDER BY user_id, item_id
    """, [POSITIVE_RATING]).fetchall()
    truth = {group: defaultdict(set) for group in GROUPS}
    for user, item, group in rows:
        truth["all"][user].add(item)
        truth[group][user].add(item)
    return truth


def load_history(con, users):
    """Training items of each user. New users get an empty set."""
    history = {user: set() for user in users}
    for user, item in con.execute("SELECT user_id, item_id FROM train").fetchall():
        if user in history:
            history[user].add(item)
    return history


def top_unseen(ranked, seen):
    """First LIST_LENGTH items the user has not already reviewed."""
    # Only the start of the list can matter, so skip the rest to save time.
    return [item for item in ranked[:LIST_LENGTH + len(seen)] if item not in seen][:LIST_LENGTH]


def recommend_random(con, history, seed=0):
    catalogue = [item for (item,) in con.execute("SELECT DISTINCT item_id FROM train ORDER BY 1").fetchall()]
    rng = np.random.default_rng(seed)
    recommendations = {}
    for user, seen in history.items():
        size = min(LIST_LENGTH + len(seen), len(catalogue))
        picks = [catalogue[i] for i in rng.choice(len(catalogue), size, replace=False)]
        recommendations[user] = top_unseen(picks, seen)
    return recommendations


def rank_by_popularity(con, days=None):
    """Items with the most positive training reviews, optionally only recent ones."""
    return [item for (item,) in con.execute("""
        SELECT item_id
        FROM train, warehouse.split_cutoffs
        WHERE rating >= $rating
          AND ($days IS NULL OR reviewed_at >= val_start - to_days($days::INTEGER))
        GROUP BY item_id
        ORDER BY count(*) DESC, item_id  -- item_id keeps ties in a fixed order
    """, {"rating": POSITIVE_RATING, "days": days}).fetchall()]


def recommend_popular(ranked, history):
    return {user: top_unseen(ranked, seen) for user, seen in history.items()}


def similar_items(con, history):
    """Items reviewed by the same people as the user's past items: {user: [item, ...]}.

    Each shared reviewer adds 1 / sqrt(reviews of A * reviews of B), which is cosine
    similarity. Without it, very popular items would look similar to everything.
    """
    known_users = [user for user, seen in history.items() if seen]
    rows = con.execute("""
        WITH item_counts AS (
            SELECT item_id, count(*) AS reviews FROM train GROUP BY item_id
        )
        SELECT past.user_id, other.item_id
        FROM train AS past
        JOIN train AS neighbour
          ON neighbour.item_id = past.item_id AND neighbour.user_id <> past.user_id
        JOIN train AS other
          ON other.user_id = neighbour.user_id AND other.item_id <> past.item_id
        JOIN item_counts AS past_count ON past_count.item_id = past.item_id
        JOIN item_counts AS other_count ON other_count.item_id = other.item_id
        WHERE past.user_id IN (SELECT unnest($users))
        GROUP BY past.user_id, other.item_id
        -- Rounding stops tiny floating-point differences from changing the order.
        ORDER BY past.user_id,
                 round(sum(1 / sqrt(past_count.reviews * other_count.reviews)), 9) DESC,
                 other.item_id
    """, {"users": known_users}).fetchall()
    similar = defaultdict(list)
    for user, item in rows:
        similar[user].append(item)
    return similar


def recommend_item_to_item(similar, fallback, history):
    """Similar items first, then popular items to fill the remaining places."""
    recommendations = {}
    for user, seen in history.items():
        first = top_unseen(similar.get(user, []), seen)
        chosen = set(first)
        rest = [item for item in fallback[user] if item not in chosen]
        recommendations[user] = (first + rest)[:LIST_LENGTH]
    return recommendations


def print_scores(name, scores):
    cells = []
    for values in scores.values():
        low, high = confidence_interval(values)
        cells.append(f"{values.mean():>7.3%} [{low:.3%}, {high:.3%}]")
    print(f"  {name:<24}" + "".join(f"{cell:<29}" for cell in cells))


def main(category):
    con = connect(warehouse_path(category))
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    known_items = {item for (item,) in con.execute("SELECT DISTINCT item_id FROM train").fetchall()}

    models = {
        "random": recommend_random(con, history),
        "popular (all time)": recommend_popular(rank_by_popularity(con), history),
    }
    for days in WINDOWS:
        models[f"popular ({days} days)"] = recommend_popular(rank_by_popularity(con, days), history)

    # Recall@100 picks the window: retrieval must find good items, ranking orders them.
    scores = {name: score_users(recs, truth["all"]) for name, recs in models.items()}
    best = max((f"popular ({days} days)" for days in WINDOWS), key=lambda name: scores[name]["Recall@100"].mean())

    similar = similar_items(con, history)
    models["item-to-item"] = recommend_item_to_item(similar, models[best], history)

    ceiling = np.mean([len(items & known_items) / len(items) for items in truth["all"].values()])
    print(f"Best possible recall without new items: {ceiling:.1%}")
    print(f"Best recent window by Recall@100: {best}")
    known_users = sum(1 for seen in history.values() if seen)
    print(f"Known users with item-to-item suggestions: {len(similar):,} of {known_users:,}")

    for group in GROUPS:
        print(f"\n{group}: {len(truth[group]):,} users, "
              f"{sum(map(len, truth[group].values())):,} items to find  [95% range]")
        print(" " * 26 + "".join(f"{metric:<29}" for metric in ("Recall@10", "Recall@100", "NDCG@10")))
        for name, recs in models.items():
            print_scores(name, score_users(recs, truth[group]))

    # Both models see the same users, so the range of the difference is a fairer test
    # than checking whether two separate ranges overlap.
    print("\nDifference, first minus second  [95% range]")
    for first, second, group in [
        (best, "popular (all time)", "all"),
        ("item-to-item", best, "all"),
        ("item-to-item", best, "known user, known item"),
    ]:
        a, b = (score_users(models[name], truth[group]) for name in (first, second))
        print(f"  {first} vs {second}, {group}")
        print_scores("", {metric: a[metric] - b[metric] for metric in a})

    print("\nCoverage of the training catalogue")
    for name, recs in models.items():
        print(f"  {name:<24}top 10: {coverage(recs, len(known_items), 10):>8.3%}   "
              f"top 100: {coverage(recs, len(known_items), 100):>8.3%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", help="for example All_Beauty")
    main(parser.parse_args().category)
