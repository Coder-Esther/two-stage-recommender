"""Build the ranker's examples for one date: candidates, clues and answers.

Usage: .venv\\Scripts\\python.exe src\\features.py Musical_Instruments --back 365

--back 0 is the exam date. Larger values are past dates to learn from. Each date gets
its own two-tower model, because one trained on later data would already know the
answers. --exam test does the same for the test split (see baselines.connect).
"""

import argparse
import time

import numpy as np
import torch

from baselines import (
    BEST_DAYS, BEST_SHARED, LIST_LENGTH, connect, load_history, load_truth, rank_by_popularity,
    recommend_item_to_item, recommend_popular, similar_items,
)
from pipeline import ROOT, warehouse_path
from train_two_tower import BATCH, LEARNING_RATE
from two_tower import Catalogue, TwoTower, mix, pad_histories, recommend, train_step

# Days of data and training steps, both chosen in stage 3. Past dates use the same
# fixed steps. Stopping at the best score would mean peeking at their answers.
TWO_TOWER = {"Musical_Instruments": (90, 400)}

ITEM_CLUES = ["likes_7d", "likes_30d", "likes_90d", "likes_365d", "trend", "reviews", "average_rating", "age_days"]
USER_CLUES = ["user_reviews", "user_average_rating", "user_days_since_review"]
MATCH_CLUES = ["same_store_items", "item_to_item_score", "two_tower_score", "retrieval_place"]
CLUES = ITEM_CLUES + USER_CLUES + MATCH_CLUES


def features_path(category, back, exam="val", seed=0):
    name = f"back_{back}" if (exam, seed) == ("val", 0) else f"{exam}_seed{seed}_back_{back}"
    return ROOT / "data" / "features" / category.lower() / f"{name}.npz"


def fit_two_tower(con, days, steps, seed=0):
    torch.manual_seed(seed)
    catalogue = Catalogue(con, days)
    model = TwoTower(catalogue, use_text=True)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(steps):
        train_step(model, optimiser, catalogue, BATCH)
    return model, catalogue


def item_clues(con, catalogue):
    """One row per item in catalogue order. Items without reviews get blanks."""
    table = np.full((len(catalogue.items), len(ITEM_CLUES)), np.nan, dtype=np.float32)
    # `train` ends at the cut-off, so none of these numbers can include the future.
    for item, *values in con.execute("""
        SELECT
            item_id,
            count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 7 DAY),
            count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 30 DAY),
            count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 90 DAY),
            count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 365 DAY),
            -- 1 is steady, above 1 is rising. Adding 1 avoids dividing by zero.
            3.0 * (count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 30 DAY) + 1)
                / (count(*) FILTER (rating >= 4 AND reviewed_at >= moment - INTERVAL 90 DAY) + 3),
            count(*),
            avg(rating),
            date_diff('day', min(reviewed_at), any_value(moment))
        FROM train, cutoff
        GROUP BY item_id
    """).fetchall():
        table[catalogue.position[item]] = [float(value) for value in values]
    return table


def user_clues(con, users):
    """One row per known user, plus a last row for "any new user"."""
    table = np.full((len(users) + 1, len(USER_CLUES)), np.nan, dtype=np.float32)
    table[-1, 0] = 0  # a new user has no reviews, and everything else is unknown
    row_of = {user: row for row, user in enumerate(users)}
    for user, *values in con.execute("""
        SELECT user_id, count(*), avg(rating), date_diff('day', max(reviewed_at), any_value(moment))
        FROM train, cutoff
        WHERE user_id IN (SELECT unnest($users))
        GROUP BY user_id
    """, {"users": users}).fetchall():
        table[row_of[user]] = [float(value) for value in values]
    return table


@torch.no_grad()
def match_clues(model, catalogue, users, candidates, history, similar):
    """How well each candidate fits each user. The last row is "any new user"."""
    model.eval()
    table = np.full((*candidates.shape, len(MATCH_CLUES)), np.nan, dtype=np.float32)
    table[:, :, 0] = 0
    table[:, :, 3] = np.arange(1, candidates.shape[1] + 1)
    stores = catalogue.stores.numpy()
    for row, user in enumerate(users):
        past = stores[[catalogue.position[item] for item in history[user]]]
        past = past[past > 0]  # 0 means the store is unknown, which is not a match
        if len(past):
            table[row, :, 0] = (stores[candidates[row]][:, None] == past[None, :]).sum(axis=1)
        scores = similar.get(user)
        if scores:
            table[row, :, 1] = [scores.get(catalogue.items[i], np.nan) for i in candidates[row]]
    item_vectors = model.item_tower(catalogue, torch.arange(catalogue.known))
    liked = [catalogue.liked.get(user, []) for user in users] + [[]]
    for start in range(0, len(liked), 2048):
        user_vectors = model.user_tower(catalogue, pad_histories(liked[start:start + 2048]))
        chosen = item_vectors[torch.from_numpy(candidates[start:start + 2048])]
        table[start:start + 2048, :, 2] = torch.einsum("ud,ucd->uc", user_vectors, chosen).numpy()
    return table


def candidate_lists(con, model, catalogue, history, ranking, min_shared, length=LIST_LENGTH):
    """Retrieval: the two-tower and item-to-item mix for each user in history."""
    similar = similar_items(con, history, min_shared)
    lists = mix(
        recommend(model, catalogue, history, length),
        recommend_item_to_item(similar, recommend_popular(ranking, history), history),
        length,
    )
    return lists, similar


def describe(con, model, catalogue, known, new_user, lists, history, similar, item_table):
    """Candidates as catalogue positions, and their clues. The last row is new_user."""
    candidates = np.array([[catalogue.position[item] for item in lists[user]] for user in [*known, new_user]])
    users = np.broadcast_to(user_clues(con, known)[:, None, :], (*candidates.shape, len(USER_CLUES)))
    match = match_clues(model, catalogue, known, candidates, history, similar)
    return candidates, np.concatenate([item_table[candidates], users, match], axis=2)


def build_examples(con, model, catalogue, days, min_shared, keep_all_users, length=LIST_LENGTH):
    """Candidates and clues for each user, and which candidates they went on to like.

    All new users share one row of candidates, because nothing tells them apart.
    """
    truth = load_truth(con)["all"]
    history = load_history(con, truth)
    known = [user for user in truth if history[user]]
    new_user = next(user for user in truth if not history[user])
    history = {user: history[user] for user in [*known, new_user]}  # one stands for all new users
    lists, similar = candidate_lists(
        con, model, catalogue, history, rank_by_popularity(con, days), min_shared, length
    )
    found = {user: [item in truth[user] for item in lists[user]] for user in known}
    # A user with no correct candidate teaches the ranker nothing: every order is
    # equally wrong. Validation keeps everyone, so that its scores stay honest.
    known = [user for user in known if keep_all_users or any(found[user])]
    candidates, clues = describe(
        con, model, catalogue, known, new_user, lists, history, similar, item_clues(con, catalogue)
    )
    return {
        "users": np.array(known),
        "items": np.array(catalogue.items),
        "candidates": candidates,
        "clues": clues,
        "labels": np.array([found[user] for user in known]),
    }


def main(category, back, exam, seed):
    started = time.time()
    torch.use_deterministic_algorithms(True)
    con = connect(warehouse_path(category), back, exam)
    days, steps = TWO_TOWER[category]
    model, catalogue = fit_two_tower(con, days, steps, seed)
    print(f"{back} days back: two-tower trained on {len(catalogue.targets):,} examples, {time.time() - started:.0f}s", flush=True)
    data = build_examples(con, model, catalogue, BEST_DAYS[category], BEST_SHARED[category], keep_all_users=back == 0)
    path = features_path(category, back, exam, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    print(f"{len(data['users']):,} known users, {time.time() - started:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", choices=list(TWO_TOWER))
    parser.add_argument("--back", type=int, default=0, help="days before the exam starts")
    parser.add_argument("--exam", choices=["val", "test", "old"], default="val")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.category, args.back, args.exam, args.seed)
