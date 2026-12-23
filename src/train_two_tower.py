"""Train the two-tower model, or compare the trained models with popularity.

Train one setting:   .venv\\Scripts\\python.exe src\\train_two_tower.py All_Beauty --text --days 90
Compare the best:    .venv\\Scripts\\python.exe src\\train_two_tower.py All_Beauty --report
Add --seed 1 to the report to see another random start.

Choices are made on validation. The test split is never read here.
"""

import argparse
import copy
import time

import numpy as np
import torch

from baselines import (
    BEST_DAYS, BEST_SHARED, GROUPS, LIST_LENGTH, connect, load_history, load_truth, print_scores,
    rank_by_popularity, recommend_item_to_item, recommend_popular, similar_items,
)
from metrics import coverage, score_users
from pipeline import ROOT, warehouse_path
from two_tower import Catalogue, TwoTower, mix, recommend, train_step

BATCH = 1024
LEARNING_RATE = 3e-3
CHECK_EVERY = 100
PATIENCE = 4  # stop after this many checks in a row without a better score
CHECK_USERS = 50_000  # enough users to compare checkpoints without slowing training down


def model_dir(category):
    return ROOT / "data" / "models" / category.lower()


def recall_100(model, catalogue, history, truth):
    recs = recommend(model, catalogue, history, LIST_LENGTH)
    return score_users(recs, truth["all"])["Recall@100"].mean()


def train(category, use_text, days, steps, seed):
    torch.manual_seed(seed)
    con = connect(warehouse_path(category))
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    # The same users are used for every setting, so the scores can be compared.
    users = sorted(truth["all"])
    if len(users) > CHECK_USERS:
        users = np.random.default_rng(0).choice(users, CHECK_USERS, replace=False).tolist()
    truth = {"all": {user: truth["all"][user] for user in users}}
    history = {user: history[user] for user in users}
    catalogue = Catalogue(con, days)
    model = TwoTower(catalogue, use_text)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"{len(catalogue.targets):,} examples, {len(catalogue.word_index):,} words, "
          f"{len(catalogue.store_index):,} stores, {int(catalogue.ids.max()):,} item IDs")

    best = {"recall": -1.0}
    started = time.time()
    for step in range(1, steps + 1):
        loss = train_step(model, optimiser, catalogue, BATCH)
        if step % CHECK_EVERY == 0:
            recall = recall_100(model, catalogue, history, truth)
            print(f"step {step:>5}  loss {loss:.3f}  Recall@100 {recall:.3%}  "
                  f"{time.time() - started:.0f}s", flush=True)
            # Later steps can start memorising, so keep the best model, not the last.
            if recall > best["recall"]:
                best = {"recall": float(recall), "step": step, "state": copy.deepcopy(model.state_dict())}
            elif step - best["step"] >= PATIENCE * CHECK_EVERY:
                break

    best |= {"use_text": use_text, "days": days, "seed": seed}
    folder = model_dir(category)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{'text' if use_text else 'ids'}_{days or 'all'}_seed{seed}.pt"
    torch.save(best, folder / name)
    print(f"Best: step {best['step']}, Recall@100 {best['recall']:.3%}, saved {name}")


def load_model(con, saved):
    catalogue = Catalogue(con, saved["days"])
    model = TwoTower(catalogue, saved["use_text"])
    model.load_state_dict(saved["state"])
    return model, catalogue


def report(category, seed):
    con = connect(warehouse_path(category))
    truth = load_truth(con)
    history = load_history(con, truth["all"])
    saved = [torch.load(path) for path in sorted(model_dir(category).glob("*.pt"))]

    print("Trained settings")
    for run in saved:
        print(f"  {'text' if run['use_text'] else 'ids':<5} days={run['days'] or 'all':<5} seed={run['seed']} "
              f"best step={run['step']:<5} Recall@100={run['recall']:.3%}")
    # Seed 0 only, so extra seeds measure luck and never help a setting get picked.
    first_seed = [run for run in saved if run["seed"] == 0]
    ids, text = (
        max((run for run in first_seed if run["use_text"] == use_text), key=lambda run: run["recall"])
        for use_text in (False, True)
    )
    print(f"Chosen: ids days={ids['days'] or 'all'}, text days={text['days'] or 'all'}. Showing seed {seed}")
    ids, text = (
        next(run for run in saved if (run["use_text"], run["days"], run["seed"]) == (best["use_text"], best["days"], seed))
        for best in (ids, text)
    )

    popular = recommend_popular(rank_by_popularity(con, BEST_DAYS[category]), history)
    popular_name = f"popular ({BEST_DAYS[category]} days)"
    similar = similar_items(con, history, BEST_SHARED[category])
    models = {popular_name: popular, "item-to-item": recommend_item_to_item(similar, popular, history)}
    model, catalogue = load_model(con, ids)
    models["two-tower, IDs only"] = recommend(model, catalogue, history, LIST_LENGTH)
    model, catalogue = load_model(con, text)
    models["two-tower"] = recommend(model, catalogue, history, LIST_LENGTH)
    models["mix"] = mix(models["two-tower"], popular, LIST_LENGTH)
    models["mix, item-to-item"] = mix(models["two-tower"], models["item-to-item"], LIST_LENGTH)
    models["two-tower, full"] = recommend(model, catalogue, history, LIST_LENGTH, "all")
    models["mix, full"] = mix(models["two-tower, full"], popular, LIST_LENGTH)

    for group in GROUPS:
        print(f"\n{group}: {len(truth[group]):,} users  [95% range]")
        print(" " * 26 + "".join(f"{metric:<29}" for metric in ("Recall@10", "Recall@100", "NDCG@10")))
        for name, recs in models.items():
            print_scores(name, score_users(recs, truth[group]))

    print(f"\nDifference from {popular_name}  [95% range]")
    for group in GROUPS[:2]:
        base = score_users(popular, truth[group])
        print(f"  {group}")
        for name in list(models)[1:]:
            scores = score_users(models[name], truth[group])
            print_scores(name, {metric: scores[metric] - base[metric] for metric in base})

    # When new items compete with popular ones, a score of 0 could hide some learning.
    # Ranking new items only against each other shows whether titles teach anything.
    new_items = len(catalogue.items) - catalogue.known
    print(f"\nRanking the {new_items:,} new items against each other  [95% range]")
    print(f"  Random Recall@100 would be {LIST_LENGTH / new_items:.3%}")
    only_new = recommend(model, catalogue, history, LIST_LENGTH, "new")
    for group in ("known user, new item", "new user, new item"):
        print_scores(group, score_users(only_new, truth[group]))

    known = set(catalogue.items[:catalogue.known])
    print("\nWhat gets shown in the top 100")
    for name, recs in models.items():
        new_share = np.mean([sum(item not in known for item in items) / len(items) for items in recs.values()])
        print(f"  {name:<24}coverage of training items {coverage(recs, len(known), 100):>8.3%}   "
              f"new items per list {new_share:>7.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", help="for example All_Beauty")
    parser.add_argument("--text", action="store_true", help="use title words and stores, not only item IDs")
    parser.add_argument("--days", type=int, help="learn only from the last N days of training")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", action="store_true", help="compare the saved models instead of training")
    args = parser.parse_args()
    if args.report:
        report(args.category, args.seed)
    else:
        train(args.category, args.text, args.days, args.steps, args.seed)
