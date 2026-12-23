"""Train the ranker on past dates and score it on validation.

Usage: .venv\\Scripts\\python.exe src\\ranker.py Musical_Instruments

Run src/features.py first, for --back 0 and for each date in PAST_DATES.
"""

import argparse

import lightgbm as lgb
import numpy as np

from baselines import (
    BEST_DAYS, GROUPS, connect, load_history, load_truth, print_scores, rank_by_popularity, recommend_popular,
)
from features import CLUES, ITEM_CLUES, features_path
from metrics import score_users
from pipeline import ROOT, warehouse_path

# Each date's future is as long as validation (about a year) and ends before it starts.
CHECK_DATE = 365
# These futures end before CHECK_DATE begins, so no review is an answer in both.
OLD_DATES = [730, 820, 910]
PAST_DATES = [CHECK_DATE, 455, 545, 635, *OLD_DATES]
MAX_TREES = 500
SETTINGS = {
    "objective": "lambdarank",  # learns from which of two items should come first
    "metric": "ndcg",
    "eval_at": [10],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,  # stops trees from memorising a handful of cases
    "num_threads": 4,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def load_examples(category, back, exam="val", seed=0):
    path = features_path(category, back, exam, seed)
    if not path.exists():
        raise FileNotFoundError(f"Run src/features.py {category} --back {back} --exam {exam} --seed {seed} first")
    with np.load(path) as data:
        return dict(data)


def training_rows(data):
    """One row per known user and candidate, with the users one after another.

    The last row of clues is the list that every new user shares. It is left out: a
    few dates give only a few such lists, so the ranker would memorise their items.
    """
    clues, labels = data["clues"][:-1], data["labels"]
    return clues.reshape(-1, clues.shape[2]), labels.reshape(-1).astype(np.int8), np.full(len(labels), labels.shape[1])


def dataset(parts, columns):
    clues, labels, groups = (np.concatenate(part) for part in zip(*parts))
    return lgb.Dataset(clues[:, columns], labels, group=groups, feature_name=[CLUES[i] for i in columns])


def train(parts, columns):
    """Choose the number of trees on the newest past date, then train on every date.

    parts: {days back: rows}
    """
    check = lgb.train(
        SETTINGS,
        dataset([parts[back] for back in OLD_DATES], columns),
        MAX_TREES,
        valid_sets=[dataset([parts[CHECK_DATE]], columns)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    trees = check.best_iteration
    return lgb.train(SETTINGS, dataset(list(parts.values()), columns), trees), trees


def reorder(data, scores, history):
    """Each user's candidates, best score first. New users share the last row."""
    order = np.argsort(-scores, axis=1, kind="stable")  # stable: ties keep retrieval's order
    ranked = data["items"][np.take_along_axis(data["candidates"], order, axis=1)].tolist()
    row_of = {user: row for row, user in enumerate(data["users"].tolist())}
    return {user: ranked[row_of.get(user, -1)] for user in history}


def main(category):
    parts = {back: training_rows(load_examples(category, back)) for back in PAST_DATES}
    examples = sum(len(groups) for _, _, groups in parts.values())
    print(f"Learning from {examples:,} user lists on {len(parts)} past dates")

    con = connect(warehouse_path(category))
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    data = load_examples(category, 0)
    if set(data["users"].tolist()) != {user for user, seen in history.items() if seen}:
        raise ValueError("The saved examples do not match the warehouse. Run src/features.py again.")

    shape = data["candidates"].shape
    popular_name = f"popular ({BEST_DAYS[category]} days)"
    retrieval_order = -data["clues"][:, :, CLUES.index("retrieval_place")]
    models = {
        popular_name: recommend_popular(rank_by_popularity(con, BEST_DAYS[category]), history),
        "retrieval order": reorder(data, retrieval_order, history),
        "two-tower score only": reorder(data, data["clues"][:, :, CLUES.index("two_tower_score")], history),
    }
    for name, clues in (("ranker, item clues only", ITEM_CLUES), ("ranker", CLUES)):
        columns = [CLUES.index(clue) for clue in clues]
        booster, trees = train(parts, columns)
        print(f"{name}: {trees} trees")
        scores = booster.predict(data["clues"].reshape(-1, len(CLUES))[:, columns]).reshape(shape)
        scores[-1] = retrieval_order[-1]  # new users keep retrieval's order
        models[name] = reorder(data, scores, history)
    folder = ROOT / "data" / "models" / category.lower()
    booster.save_model(folder / "ranker.txt")

    for group in GROUPS:
        if "new item" in group:
            continue  # retrieval never offers new items, so every order scores 0
        print(f"\n{group}: {len(truth[group]):,} users  [95% range]")
        print(" " * 26 + "".join(f"{metric:<29}" for metric in ("Recall@10", "Recall@100", "NDCG@10")))
        scores = {name: score_users(recs, truth[group]) for name, recs in models.items()}
        for name in models:
            print_scores(name, scores[name])
        for base in ("retrieval order", popular_name):
            print(f"  Ranker minus {base}")
            print_scores("", {metric: scores["ranker"][metric] - scores[base][metric] for metric in scores[base]})

    print("\nWhich clues the ranker used most (share of total improvement)")
    gains = booster.feature_importance("gain")
    for i in np.argsort(-gains):
        print(f"  {CLUES[i]:<24}{gains[i] / gains.sum():>7.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", help="for example Musical_Instruments")
    main(parser.parse_args().category)
