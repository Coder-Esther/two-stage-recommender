"""Warn when the recommendations need attention.

Check the running service:  .venv\\Scripts\\python.exe src\\monitor.py live
Replay the test period:     .venv\\Scripts\\python.exe src\\monitor.py replay

The replay shows what the monitor would have said month by month after the models
were trained. It repeats results already seen in stage 5 and changes no model.
"""

import argparse
import datetime
import json
import sqlite3
import urllib.request
from contextlib import closing

import numpy as np

from baselines import POSITIVE_RATING, connect
from metrics import confidence_interval, recall_at_k
from pipeline import warehouse_path

# Starting points to adjust with experience. They are not tuned on our data.
MAX_AGE_DAYS = 30
MAX_RECALL_DROP = 0.20  # compared with the first month after training
MAX_NEW_ITEM_RISE = 0.10  # rise in the share of likes for items the models don't know
MIN_USERS = 1000  # with fewer users, recall is too uncertain to judge
MAX_ERROR_SHARE = 0.01
MAX_P95_MILLISECONDS = 200
MONTH_DAYS = 30


def check_quality(month, first):
    """Warnings for one month of real behaviour, compared with the first month."""
    warnings = []
    if month["age_days"] > MAX_AGE_DAYS:
        warnings.append("models are old")
    if month["users"] < MIN_USERS:
        return [*warnings, "too few users to judge quality"]
    # The top of the 95% range must be below the limit, so bad luck alone rarely warns.
    if month["recall_high"] < first["recall"] * (1 - MAX_RECALL_DROP):
        warnings.append("recall has dropped")
    if month["new_item_share"] > first["new_item_share"] + MAX_NEW_ITEM_RISE:
        warnings.append("many new items")
    return warnings


def check_service(health, stats, today):
    """Warnings about the running service."""
    warnings = []
    age = (today - datetime.date.fromisoformat(health["trained_until"])).days
    if age > MAX_AGE_DAYS:
        warnings.append(f"models are {age} days old")
    if stats["requests"] and stats["errors"] / stats["requests"] > MAX_ERROR_SHARE:
        warnings.append(f"{stats['errors']} of {stats['requests']} requests failed")
    if stats["p95_milliseconds"] and stats["p95_milliseconds"] > MAX_P95_MILLISECONDS:
        warnings.append(f"slow answers: 95% take up to {stats['p95_milliseconds']:.0f} ms")
    return warnings


def replay(category):
    from export import EXAM, serving_path  # needs the machine learning libraries, unlike the live check

    with closing(sqlite3.connect(serving_path(category))) as db:
        personal = dict(db.execute("SELECT user_id, items FROM personal"))
        popular = [item for (item,) in db.execute("SELECT item_id FROM popular ORDER BY place LIMIT 10")]
    con = connect(warehouse_path(category), exam=EXAM)
    months = {}
    for month, user, item, known in con.execute("""
        SELECT
            date_diff('day', moment, reviewed_at) // $days, user_id, item_id,
            item_id IN (SELECT item_id FROM train)
        FROM future, cutoff
        WHERE rating >= $rating
        ORDER BY ALL
    """, {"days": MONTH_DAYS, "rating": POSITIVE_RATING}).fetchall():
        data = months.setdefault(int(month), {"liked": {}, "known_items": []})
        data["liked"].setdefault(user, set()).add(item)
        data["known_items"].append(known)

    print(f"{'days since':<12}{'users':>8}{'Recall@10':>11}  {'95% range':<16}"
          f"{'popular':>9}{'new users':>11}{'new items':>11}  warnings")
    first = None
    for number, data in sorted(months.items()):
        users = data["liked"]
        lists = {user: personal[user].split(",") if user in personal else popular for user in users}
        recall = np.array([recall_at_k(lists[user], items, 10) for user, items in users.items()])
        control = np.mean([recall_at_k(popular, items, 10) for items in users.values()])
        low, high = confidence_interval(recall)
        month = {
            "age_days": (number + 1) * MONTH_DAYS,  # the age when the month is over
            "users": len(users),
            "recall": recall.mean(),
            "recall_high": high,
            "new_item_share": 1 - np.mean(data["known_items"]),
        }
        first = first or month
        new_users = np.mean([user not in personal for user in users])
        print(f"{month['age_days']:<12}{len(users):>8,}{recall.mean():>11.2%}  [{low:.2%}, {high:.2%}]  {control:>9.2%}"
              f"{new_users:>11.1%}{month['new_item_share']:>11.1%}  {', '.join(check_quality(month, first)) or 'none'}")

    liked = {}
    for data in months.values():
        for user, items in data["liked"].items():
            liked.setdefault(user, set()).update(items)
    total = np.mean([
        recall_at_k(personal[user].split(",") if user in personal else popular, items, 10)
        for user, items in liked.items()
    ])
    print(f"\nWhole period: Recall@10 {total:.3%} for {len(liked):,} users. Stage 5 should show the same.")


def live(url, today):
    def read(page):
        with urllib.request.urlopen(f"{url}{page}", timeout=10) as response:
            return json.load(response)

    try:
        health, stats = read("/health"), read("/stats")
    except OSError as error:
        print(f"WARNING: the service is not answering: {error}")
        return 1
    print(json.dumps({"health": health, "stats": stats}, indent=2))
    warnings = check_service(health, stats, today)
    for warning in warnings:
        print(f"WARNING: {warning}")
    if not warnings:
        print("All good")
    return 1 if warnings else 0  # lets a scheduler notice the problem


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["live", "replay"])
    parser.add_argument("--category", default="Musical_Instruments")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--today", type=datetime.date.fromisoformat, default=datetime.date.today(),
                        help="pretend it is this date, for example 2022-06-20")
    args = parser.parse_args()
    if args.mode == "replay":
        replay(args.category)
    else:
        raise SystemExit(live(args.url, args.today))
