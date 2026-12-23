"""Check the baselines on tiny made-up data where we know the answers."""

import pytest

import baselines
from pipeline import build
from test_small import item, review, write_raw

DAY = 24 * 60 * 60 * 1000

# (user, item, day, rating). With 21 rows in total, the cut-offs put the first 16 in
# train, the next 2 in validation and the last 3 in test.
TRAIN = [
    ("u1", "old", 1, 5), ("u2", "old", 2, 5), ("u3", "old", 3, 5), ("u4", "old", 4, 5),
    ("u5", "disliked", 5, 1), ("u6", "disliked", 6, 1), ("u7", "disliked", 7, 1),
    ("u8", "disliked", 8, 1), ("u9", "disliked", 9, 1),
    ("known", "x", 10, 5), ("friend", "x", 11, 5), ("friend", "y", 12, 5),
    ("u10", "new_hit", 96, 5), ("u11", "new_hit", 97, 5), ("u12", "new_hit", 98, 5),
    ("u13", "z", 99, 5),
]
FUTURE = [("known", "y", 100, 5), ("fresh", "old", 101, 5), ("f1", "z", 102, 5), ("f2", "z", 103, 5),
          ("f3", "z", 104, 5)]
OTHER_FUTURE = [("known", "z", 100, 5), ("fresh", "y", 101, 5), ("f1", "y", 102, 1), ("f2", "y", 103, 5),
                ("f3", "y", 104, 5)]


def open_tiny(folder, rows, extra_items=()):
    folder.mkdir()
    write_raw(
        folder,
        [review(user, name, day * DAY, float(rating)) for user, name, day, rating in rows],
        [item(name) for name in ("old", "disliked", "x", "y", "z", "new_hit", *extra_items)],
    )
    build("Tiny", folder, folder / "tiny.duckdb")
    return baselines.connect(folder / "tiny.duckdb")


@pytest.fixture
def con(tmp_path):
    with open_tiny(tmp_path / "tiny", TRAIN + FUTURE) as connection:
        yield connection


def test_popularity_ignores_low_ratings(con):
    ranked = baselines.rank_by_popularity(con)
    assert ranked[0] == "old"
    assert "disliked" not in ranked


def test_recent_popularity_ignores_old_reviews(con):
    assert baselines.rank_by_popularity(con, days=30) == ["new_hit", "z"]


def test_similar_items_come_first_and_seen_items_are_removed(con):
    history = baselines.load_history(con, ["known", "fresh"])
    popular = baselines.recommend_popular(baselines.rank_by_popularity(con), history)
    result = baselines.recommend_item_to_item(baselines.similar_items(con, history, 1), popular, history)
    assert result["known"][0] == "y"  # "friend" reviewed both x and y
    assert "x" not in result["known"]
    assert result["fresh"] == popular["fresh"]  # no history, so popular items only
    assert all(len(items) == len(set(items)) for items in result.values())


def test_pairs_with_too_few_shared_reviewers_are_dropped(con):
    history = baselines.load_history(con, ["known"])
    assert list(baselines.similar_items(con, history, 1)["known"]) == ["y"]
    assert not baselines.similar_items(con, history, 2)  # only "friend" links x and y


def test_truth_holds_only_liked_validation_items(con):
    truth = baselines.load_truth(con)
    assert dict(truth["all"]) == {"known": {"y"}, "fresh": {"old"}}
    assert dict(truth["known user, known item"]) == {"known": {"y"}}
    assert dict(truth["new user, known item"]) == {"fresh": {"old"}}


def test_changing_the_future_does_not_change_recommendations(tmp_path):
    """The leakage check: only what happens after the cut-off differs."""
    results = []
    for name, future in (("a", FUTURE), ("b", OTHER_FUTURE)):
        with open_tiny(tmp_path / name, TRAIN + future) as con:
            history = baselines.load_history(con, ["known", "fresh"])
            results.append((
                history,
                baselines.recommend_random(con, history),
                baselines.rank_by_popularity(con),
                baselines.rank_by_popularity(con, days=30),
                baselines.similar_items(con, history, 1),
            ))
    assert results[0] == results[1]
