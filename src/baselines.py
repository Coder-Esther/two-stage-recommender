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
MIN_SHARED = [2, 3, 5, 10]  # how many reviewers two items must share to count as similar
# The settings that won on validation. Later stages compare against these.
BEST_DAYS = {"All_Beauty": 30, "Musical_Instruments": 90}
BEST_SHARED = {"All_Beauty": 2, "Musical_Instruments": 5}
POSITIVE_RATING = 4  # 4 and 5 stars count as "the user liked it"
GROUPS = [
    "all",
    "known user, known item",
    "known user, new item",
    "new user, known item",
    "new user, new item",
]


def connect(path, days_back=0, exam="val"):
    """Open the warehouse as it looked on one date.

    `train` holds everything before that date, and is all a model may read. `future`
    holds what happened next, for checking its answers.

    exam: which split is being predicted.
        "val"   the date is the start of validation
        "test"  the date is the start of test, so validation counts as the past
        "old"   answers come from test, but models stop at the start of validation.
                This shows the cost of not retraining for a year.
    days_back: go further back, so that the ranker can learn from past dates.
    """
    con = duckdb.connect(str(path), read_only=True)
    con.execute("""
        CREATE TEMP TABLE cutoff AS
        WITH dates AS (
            SELECT
                CASE WHEN $exam = 'test' THEN test_start ELSE val_start END AS exam_start,
                -- Every past date gets a future as long as the validation period.
                test_start - val_start AS future_length,
                val_start,
                test_start
            FROM warehouse.split_cutoffs
        )
        SELECT
            exam_start,
            exam_start - to_days($back::INTEGER) AS moment,
            CASE WHEN $exam = 'old' THEN test_start ELSE moment END AS future_start,
            CASE
                WHEN $exam = 'val' OR $back > 0 THEN moment + future_length
                ELSE 'infinity'::TIMESTAMP
            END AS future_end
        FROM dates
    """, {"back": days_back, "exam": exam})
    if days_back:
        overlaps = con.execute("SELECT future_end > exam_start FROM cutoff").fetchall()[0][0]
        if overlaps:
            con.close()
            raise ValueError(f"{days_back} days back is too recent: its future would overlap the {exam} split")
    con.execute("""
        CREATE TEMP TABLE train AS
        SELECT user_id, item_id, reviewed_at, rating
        FROM warehouse.fact_interactions, cutoff
        WHERE reviewed_at < moment
    """)
    con.execute("""
        CREATE TEMP TABLE future AS
        SELECT user_id, item_id, reviewed_at, rating
        FROM warehouse.fact_interactions, cutoff
        WHERE reviewed_at >= future_start AND reviewed_at < future_end
    """)
    return con


def load_truth(con):
    """What each user went on to like after the cut-off: {group: {user: {item, ...}}}.

    New items stay in as misses, because a real system would face them too.
    """
    rows = con.execute("""
        SELECT
            user_id,
            item_id,
            CASE WHEN user_id IN (SELECT user_id FROM train) THEN 'known user, ' ELSE 'new user, ' END
            || CASE WHEN item_id IN (SELECT item_id FROM train) THEN 'known item' ELSE 'new item' END
        FROM future
        WHERE rating >= ?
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
    for user, item in con.execute("""
        SELECT user_id, item_id FROM train WHERE user_id IN (SELECT unnest($users))
    """, {"users": list(history)}).fetchall():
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
        FROM train, cutoff
        WHERE rating >= $rating
          AND ($days IS NULL OR reviewed_at >= moment - to_days($days::INTEGER))
        GROUP BY item_id
        ORDER BY count(*) DESC, item_id  -- item_id keeps ties in a fixed order
    """, {"rating": POSITIVE_RATING, "days": days}).fetchall()]


def recommend_popular(ranked, history):
    return {user: top_unseen(ranked, seen) for user, seen in history.items()}


def similar_items(con, history, min_shared):
    """Items reviewed by the same people as the user's past items: {user: {item: score}}, best first.

    Each shared reviewer adds 1 / sqrt(reviews of A * reviews of B), which is cosine
    similarity. Without it, very popular items would look similar to everything.
    min_shared drops pairs with too few shared reviewers, which are often coincidence.
    """
    known_users = [user for user, seen in history.items() if seen]
    # Counting each pair of items once, then looking pairs up for each user, is far
    # cheaper than walking through every neighbour of every user.
    rows = con.execute("""
        WITH wanted AS (
            SELECT user_id, item_id FROM train WHERE user_id IN (SELECT unnest($users))
        ),
        item_counts AS (
            SELECT item_id, count(*) AS reviews FROM train GROUP BY item_id
        ),
        pairs AS (
            SELECT a.item_id AS past_item, b.item_id AS other_item, count(*) AS shared
            FROM train AS a
            JOIN train AS b ON a.user_id = b.user_id AND a.item_id <> b.item_id
            WHERE a.item_id IN (SELECT item_id FROM wanted)
            GROUP BY a.item_id, b.item_id
            HAVING count(*) >= $min_shared
        ),
        scored AS (
            SELECT
                wanted.user_id,
                pairs.other_item,
                -- Rounding stops tiny floating-point differences from changing the order.
                round(sum(shared / sqrt(past_count.reviews * other_count.reviews)), 9) AS score
            FROM wanted
            JOIN pairs ON pairs.past_item = wanted.item_id
            JOIN item_counts AS past_count ON past_count.item_id = pairs.past_item
            JOIN item_counts AS other_count ON other_count.item_id = pairs.other_item
            GROUP BY wanted.user_id, pairs.other_item
        )
        SELECT scored.user_id, scored.other_item, scored.score
        FROM scored
        ANTI JOIN wanted ON wanted.user_id = scored.user_id AND wanted.item_id = scored.other_item
        QUALIFY row_number() OVER (PARTITION BY scored.user_id ORDER BY score DESC, other_item) <= $length
        ORDER BY scored.user_id, score DESC, other_item
    """, {"users": known_users, "length": LIST_LENGTH, "min_shared": min_shared}).fetchall()
    similar = defaultdict(dict)
    for user, item, score in rows:
        similar[user][item] = score
    return similar


def recommend_item_to_item(similar, fallback, history):
    """Similar items first, then popular items to fill the remaining places."""
    recommendations = {}
    for user, seen in history.items():
        first = top_unseen(list(similar.get(user, ())), seen)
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

    # Every version gives new users the same list, so known users decide between them.
    print("Item-to-item for known users and known items, by shared reviewers needed")
    best_recall = -1.0
    for min_shared in MIN_SHARED:
        candidate = similar_items(con, history, min_shared)
        recs = recommend_item_to_item(candidate, models[best], history)
        result = score_users(recs, truth["known user, known item"])
        print(f"  {min_shared:>2} or more: {len(candidate):>6,} users with suggestions   "
              + "   ".join(f"{metric} {values.mean():.3%}" for metric, values in result.items()))
        if result["Recall@100"].mean() > best_recall:
            best_recall, best_shared = result["Recall@100"].mean(), min_shared
            similar, models["item-to-item"] = candidate, recs
    print(f"Best: {best_shared} or more")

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
