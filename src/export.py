"""The overnight job: work out every recommendation and save it for the service.

Usage: .venv\\Scripts\\python.exe src\\export.py Musical_Instruments

It serves the models tested in stage 5, trained on everything before the test split.
The result is one SQLite file, so the service needs no machine learning libraries.
"""

import argparse
import datetime
import os
import sqlite3
import time

import numpy as np

from baselines import BEST_DAYS, BEST_SHARED, LIST_LENGTH, connect, load_history, rank_by_popularity
from features import CLUES, TWO_TOWER, candidate_lists, describe, fit_two_tower, item_clues
from pipeline import ROOT, warehouse_path
from ranker import PAST_DATES, load_examples, train, training_rows

EXAM, SEED = "test", 0
SAVED = 10  # recommendations saved for each user
SIMILAR = 20  # similar items saved for each item
BATCH_USERS = 50_000  # the clues for every user at once would not fit in memory
NEW_USER = ""  # stands for "any new user", as in stage 4


def serving_path(category):
    return ROOT / "data" / "serving" / f"{category.lower()}.sqlite"


def similar_for_items(con, min_shared):
    """The most similar items for each item, for new users who have clicked on something."""
    return con.execute("""
        WITH item_counts AS (SELECT item_id, count(*) AS reviews FROM train GROUP BY item_id),
        pairs AS (
            SELECT a.item_id AS item, b.item_id AS other, count(*) AS shared
            FROM train AS a
            JOIN train AS b ON a.user_id = b.user_id AND a.item_id <> b.item_id
            GROUP BY a.item_id, b.item_id
            HAVING count(*) >= $min_shared
        )
        SELECT item, other, round(shared / sqrt(x.reviews * y.reviews), 9) AS score
        FROM pairs
        JOIN item_counts AS x ON x.item_id = item
        JOIN item_counts AS y ON y.item_id = other
        QUALIFY row_number() OVER (PARTITION BY item ORDER BY score DESC, other) <= $keep
        ORDER BY item, score DESC, other
    """, {"min_shared": min_shared, "keep": SIMILAR}).fetchall()


def personal_lists(con, category, model, catalogue, booster):
    """Yield (user, [item, ...]) for every known user, a batch at a time."""
    ranking = rank_by_popularity(con, BEST_DAYS[category])
    item_table = item_clues(con, catalogue)
    users = [user for (user,) in con.execute("SELECT DISTINCT user_id FROM train ORDER BY 1").fetchall()]
    started = time.time()
    for start in range(0, len(users), BATCH_USERS):
        batch = users[start:start + BATCH_USERS]
        history = {**load_history(con, batch), NEW_USER: set()}
        lists, similar = candidate_lists(con, model, catalogue, history, ranking, BEST_SHARED[category])
        candidates, clues = describe(
            con, model, catalogue, batch, NEW_USER, lists, history, similar, item_table
        )
        scores = booster.predict(clues[:-1].reshape(-1, len(CLUES))).reshape(len(batch), LIST_LENGTH)
        best = np.argsort(-scores, axis=1, kind="stable")[:, :SAVED]
        chosen = np.take_along_axis(candidates[:-1], best, axis=1).tolist()
        yield from ((user, [catalogue.items[i] for i in row]) for user, row in zip(batch, chosen))
        print(f"  {start + len(batch):,} of {len(users):,} users, {time.time() - started:.0f}s", flush=True)


def write_database(path, about, items, popular, similar, personal):
    """Save everything the service needs. The old file stays until the new one is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_name(path.name + ".building")
    building.unlink(missing_ok=True)
    db = sqlite3.connect(building)
    try:
        db.executescript("""
            CREATE TABLE about (name TEXT PRIMARY KEY, value TEXT) WITHOUT ROWID;
            CREATE TABLE items (item_id TEXT PRIMARY KEY, title TEXT, store TEXT) WITHOUT ROWID;
            CREATE TABLE popular (place INTEGER PRIMARY KEY, item_id TEXT);
            CREATE TABLE similar (item_id TEXT, other TEXT, score REAL, PRIMARY KEY (item_id, other)) WITHOUT ROWID;
            CREATE TABLE personal (user_id TEXT PRIMARY KEY, items TEXT) WITHOUT ROWID;
        """)
        db.executemany("INSERT INTO about VALUES (?, ?)", about.items())
        db.executemany("INSERT INTO items VALUES (?, ?, ?)", items)
        db.executemany("INSERT INTO popular VALUES (?, ?)", enumerate(popular, start=1))
        db.executemany("INSERT INTO similar VALUES (?, ?, ?)", similar)
        db.executemany("INSERT INTO personal VALUES (?, ?)", ((user, ",".join(row)) for user, row in personal))
        db.commit()
    finally:
        db.close()
    os.replace(building, path)


def main(category):
    con = connect(warehouse_path(category), exam=EXAM)
    parts = {back: training_rows(load_examples(category, back, EXAM, SEED)) for back in PAST_DATES}
    booster, trees = train(parts, list(range(len(CLUES))))
    del parts  # frees memory before the large batches start
    model, catalogue = fit_two_tower(con, *TWO_TOWER[category], SEED)
    print(f"Models ready, ranker uses {trees} trees", flush=True)
    trained_until = con.execute("SELECT moment::DATE::VARCHAR FROM cutoff").fetchall()[0][0]
    write_database(
        serving_path(category),
        about={
            "category": category,
            "trained_until": trained_until,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        },
        # Only items with a review before the cut-off, because no list can hold others.
        items=con.execute("""
            SELECT item_id, title, store FROM warehouse.dim_items WHERE item_id IN (SELECT item_id FROM train)
        """).fetchall(),
        popular=rank_by_popularity(con, BEST_DAYS[category])[:LIST_LENGTH],
        similar=similar_for_items(con, BEST_SHARED[category]),
        personal=personal_lists(con, category, model, catalogue, booster),
    )
    print(f"Saved {serving_path(category).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", choices=list(TWO_TOWER))
    main(parser.parse_args().category)
