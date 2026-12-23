"""Score the final system. Rehearse on validation, then score test once.

Usage: .venv\\Scripts\\python.exe src\\evaluate.py Musical_Instruments --exam val

The settings, questions and rules were fixed in docs/stage_5.md before the test
split was scored. Nothing here may be tuned on test.
"""

import argparse

import lightgbm as lgb
import numpy as np

from baselines import (
    BEST_DAYS, BEST_SHARED, GROUPS, LIST_LENGTH, POSITIVE_RATING, connect, load_history, load_truth, print_scores,
    rank_by_popularity, recommend_item_to_item, recommend_popular, similar_items,
)
from features import CLUES, fit_two_tower
from metrics import confidence_interval, coverage, score_users
from pipeline import ROOT, warehouse_path
from ranker import PAST_DATES, load_examples, reorder, train, training_rows
from two_tower import recommend

SEEDS = [0, 1, 2]  # seed 0 gives the main tables, and the others check for luck
ALL_BEAUTY_TWO_TOWER = (30, 100)  # days of data and training steps, from stage 3
HISTORY_SIZES = [(0, 0), (1, 1), (2, 4), (5, 9), (10, None)]
BLOCK_DAYS = 90
LAST_BLOCK = 4  # few reviews come later than this, so later blocks are merged into it


def rank_candidates(data, booster):
    """Ranker scores for known users. New users, in the last row, keep retrieval's order."""
    shape = data["candidates"].shape
    scores = booster.predict(data["clues"].reshape(-1, len(CLUES))).reshape(shape)
    scores[-1] = -np.arange(shape[1])
    return scores


def final_system(ranked, popular, history):
    """Known users get the ranker. New users get the popular list."""
    return {user: ranked[user] if seen else popular[user] for user, seen in history.items()}


def build_lists(category, data, booster, popular, history):
    if set(data["users"].tolist()) != {user for user, seen in history.items() if seen}:
        raise ValueError("The saved examples do not match the warehouse. Run src/features.py again.")
    keep_order = -np.broadcast_to(np.arange(LIST_LENGTH), data["candidates"].shape)
    ranked = reorder(data, rank_candidates(data, booster), history)
    return {
        "popular": popular,
        "retrieval": reorder(data, keep_order, history),
        "ranker": ranked,
        "final system": final_system(ranked, popular, history),
    }


def difference(first, second, truth, metric):
    """Mean of first minus second, and its 95% range."""
    gap = score_users(first, truth)[metric] - score_users(second, truth)[metric]
    return gap.mean(), *confidence_interval(gap)


def is_yes(ranges):
    """The rule fixed in advance: every random start must have its whole range above zero."""
    return all(low > 0 for _, low, _ in ranges)


def ask_main_questions(lists_by_seed, truth):
    print("\nMAIN QUESTIONS (difference in points, [95% range])")
    for question, first, second, group, metric in [
        ("1. Does the final system beat popularity?", "final system", "popular", "all", "Recall@10"),
        ("2. Does the ranker beat retrieval's order?", "ranker", "retrieval", "known user, known item", "Recall@10"),
        ("3. Does retrieval beat popularity?", "retrieval", "popular", "all", "Recall@100"),
    ]:
        ranges = [difference(lists[first], lists[second], truth[group], metric) for lists in lists_by_seed.values()]
        print(f"  {question} {metric}, {group}: {'YES' if is_yes(ranges) else 'NO'}")
        for seed, (gap, low, high) in zip(lists_by_seed, ranges):
            print(f"     seed {seed}: {gap * 100:+.3f} [{low * 100:+.3f}, {high * 100:+.3f}]")


def print_tables(lists, truth, groups):
    for group in groups:
        print(f"\n{group}: {len(truth[group]):,} users  [95% range]")
        print(" " * 26 + "".join(f"{metric:<29}" for metric in ("Recall@10", "Recall@100", "NDCG@10")))
        for name, recs in lists.items():
            print_scores(name, score_users(recs, truth[group]))


def print_comparison(title, slices, lists):
    """Popularity and the final system on several slices of the answers."""
    print(f"\n{title}: Recall@10  [95% range of the difference, in points]")
    for name, answers in slices:
        if not answers:
            continue
        base = score_users(lists["popular"], answers)["Recall@10"].mean()
        final = score_users(lists["final system"], answers)["Recall@10"].mean()
        gap, low, high = difference(lists["final system"], lists["popular"], answers, "Recall@10")
        print(f"  {name:<18}{len(answers):>8,} users   popular {base:.3%}   final {final:.3%}   "
              f"{gap * 100:+.3f} [{low * 100:+.3f}, {high * 100:+.3f}]")


def by_history_size(truth, history):
    for low, high in HISTORY_SIZES:
        name = f"{low}" if low == high else f"{low} to {high}" if high else f"{low} or more"
        yield f"{name} reviews", {
            user: items for user, items in truth["all"].items()
            if len(history[user]) >= low and (high is None or len(history[user]) <= high)
        }


def by_time(con):
    """What users liked in each block of days since the models were trained."""
    blocks = {}
    for user, item, block in con.execute("""
        SELECT user_id, item_id, least(date_diff('day', moment, reviewed_at) // $days, $last)::INTEGER
        FROM future, cutoff
        WHERE rating >= $rating
        ORDER BY ALL
    """, {"days": BLOCK_DAYS, "last": LAST_BLOCK, "rating": POSITIVE_RATING}).fetchall():
        blocks.setdefault(block, {}).setdefault(user, set()).add(item)
    for block in sorted(blocks):
        start = block * BLOCK_DAYS
        yield f"day {start}+" if block == LAST_BLOCK else f"day {start} to {start + BLOCK_DAYS - 1}", blocks[block]


def evaluate_system(category, exam, seeds):
    con = connect(warehouse_path(category), exam=exam)
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    popular = recommend_popular(rank_by_popularity(con, BEST_DAYS[category]), history)
    lists_by_seed = {}
    for seed in seeds:
        parts = {back: training_rows(load_examples(category, back, exam, seed)) for back in PAST_DATES}
        booster, trees = train(parts, list(range(len(CLUES))))
        print(f"seed {seed}: ranker uses {trees} trees")
        data = load_examples(category, 0, exam, seed)
        lists_by_seed[seed] = build_lists(category, data, booster, popular, history)
    lists = lists_by_seed[seeds[0]]

    ask_main_questions(lists_by_seed, truth)
    print(f"\nEVERYTHING BELOW USES SEED {seeds[0]} AND ONLY EXPLAINS THE RESULT")
    print_tables(lists, truth, GROUPS[:2] + GROUPS[3:4])  # no list holds new items, so those groups score 0
    print_comparison("By number of past reviews", by_history_size(truth, history), lists)
    print_comparison("By time since training", by_time(con), lists)

    if exam == "test":
        old_con = connect(warehouse_path(category), exam="old")
        old_history = load_history(old_con, truth["all"])
        old_popular = recommend_popular(rank_by_popularity(old_con, BEST_DAYS[category]), old_history)
        # The exact ranker saved in stage 4, which has never seen validation.
        old_booster = lgb.Booster(model_file=ROOT / "data" / "models" / category.lower() / "ranker.txt")
        old = build_lists(category, load_examples(category, 0, "old"), old_booster, old_popular, old_history)
        print("\nCost of a year without retraining, all users: Recall@10  [95% range, in points]")
        for name in ("popular", "final system"):
            before = score_users(old[name], truth["all"])["Recall@10"].mean()
            after = score_users(lists[name], truth["all"])["Recall@10"].mean()
            gap, low, high = difference(lists[name], old[name], truth["all"], "Recall@10")
            print(f"  {name:<14} old {before:.3%}   retrained {after:.3%}   "
                  f"{gap * 100:+.3f} [{low * 100:+.3f}, {high * 100:+.3f}]")

    items = con.execute("SELECT count(DISTINCT item_id) FROM train").fetchall()[0][0]
    print("\nShare of the catalogue shown to at least one user")
    for name, recs in lists.items():
        print(f"  {name:<14} top 10: {coverage(recs, items, 10):.3%}   top 100: {coverage(recs, items, 100):.3%}")


def evaluate_all_beauty(category, exam, seeds):
    """No ranker here, because too few known users have a correct candidate."""
    con = connect(warehouse_path(category), exam=exam)
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    popular = recommend_popular(rank_by_popularity(con, BEST_DAYS[category]), history)
    similar = similar_items(con, history, BEST_SHARED[category])
    lists = {"popular": popular, "item-to-item": recommend_item_to_item(similar, popular, history)}
    for seed in seeds:
        model, catalogue = fit_two_tower(con, *ALL_BEAUTY_TWO_TOWER, seed)
        lists[f"two-tower, seed {seed}"] = recommend(model, catalogue, history, LIST_LENGTH)
    print_tables(lists, truth, GROUPS[:2] + GROUPS[3:4])
    print("\nDifference from popular, all users, in points  [95% range]")
    for name in list(lists)[1:]:
        for metric in ("Recall@10", "Recall@100"):
            gap, low, high = difference(lists[name], popular, truth["all"], metric)
            print(f"  {name:<20}{metric:<12}{gap * 100:+.3f} [{low * 100:+.3f}, {high * 100:+.3f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", choices=["All_Beauty", "Musical_Instruments"])
    parser.add_argument("--exam", choices=["val", "test"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    print(f"{args.category}, {args.exam} split")
    run = evaluate_all_beauty if args.category == "All_Beauty" else evaluate_system
    run(args.category, args.exam, args.seeds)
