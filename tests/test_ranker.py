"""Check the ranker's examples on tiny made-up data where we know the answers."""

import numpy as np
import pytest
import torch

import baselines
from features import CLUES, build_examples
from ranker import CHECK_DATE, OLD_DATES, reorder, training_rows
from test_baselines import DAY, FUTURE, TRAIN, open_tiny
from two_tower import Catalogue, TwoTower

# Validation covers days 100 and 101, so 4 days back means the cut-off is day 96.
BACK = 4
# The same reviews as TRAIN + FUTURE up to day 95, but different from day 96 on.
CHANGED = [row for row in TRAIN if row[2] < 96] + [
    ("known", "y", 96, 5), ("u11", "x", 97, 5), ("u12", "disliked", 98, 5), ("u13", "old", 99, 5),
    ("f0", "y", 100, 5),  # replaces known's review of y, which would now be a repeat
] + FUTURE[1:]


def past_date(folder, rows, days_back=BACK):
    open_tiny(folder, rows).close()
    return baselines.connect(folder / "tiny.duckdb", days_back)


def examples(con):
    torch.manual_seed(0)
    catalogue = Catalogue(con)
    model = TwoTower(catalogue, use_text=True)
    return build_examples(con, model, catalogue, days=90, min_shared=1, keep_all_users=True, length=3)


def test_past_date_only_sees_earlier_reviews(tmp_path):
    with past_date(tmp_path / "a", TRAIN + FUTURE) as con:
        latest = con.execute("SELECT max(epoch_ms(reviewed_at)) FROM train").fetchall()[0][0]
        assert latest == 12 * DAY
        # The future is as long as validation: days 96 and 97, but not 98.
        assert sorted(con.execute("SELECT user_id FROM future").fetchall()) == [("u10",), ("u11",)]


def test_date_whose_future_overlaps_validation_is_refused(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        past_date(tmp_path / "a", TRAIN + FUTURE, days_back=1)


def test_changing_the_future_does_not_change_the_clues(tmp_path):
    results = []
    for name, rows in (("a", TRAIN + FUTURE), ("b", CHANGED)):
        with past_date(tmp_path / name, rows) as con:
            results.append(examples(con))
    # "known" has a review after the cut-off only in b, so compare the shared
    # new-user row, which holds every item clue.
    np.testing.assert_array_equal(results[0]["candidates"][-1], results[1]["candidates"][-1])
    np.testing.assert_array_equal(results[0]["clues"][-1], results[1]["clues"][-1])


def test_clues_match_hand_counts(tmp_path):
    with past_date(tmp_path / "a", CHANGED) as con:
        data = examples(con)
    assert data["users"].tolist() == ["known"]
    names = data["items"][data["candidates"][0]].tolist()
    y = dict(zip(CLUES, data["clues"][0, names.index("y")].tolist()))
    # y was liked once, on day 12, which is 84 days before the cut-off.
    assert (y["likes_30d"], y["likes_90d"], y["reviews"], y["age_days"]) == (0, 1, 1, 84)
    # "known" liked x on day 10. x has 2 reviews, y has 1, and "friend" links them.
    assert (y["user_reviews"], y["user_days_since_review"]) == (1, 86)
    assert y["item_to_item_score"] == pytest.approx(1 / np.sqrt(2))
    assert "x" not in names  # already reviewed
    assert data["labels"][0].tolist() == [name == "y" for name in names]


def test_training_rows_leave_out_the_list_shared_by_new_users():
    data = {
        "clues": np.arange(3 * 3 * 2).reshape(3, 3, 2),  # two known users, then "any new user"
        "labels": np.array([[1, 0, 0], [0, 0, 1]], dtype=bool),
    }
    clues, labels, groups = training_rows(data)
    assert labels.tolist() == [1, 0, 0, 0, 0, 1]
    assert groups.tolist() == [3, 3]
    assert clues.tolist() == data["clues"][:2].reshape(6, 2).tolist()


def test_dates_that_choose_the_tree_count_share_no_answers():
    # Validation lasts 362 days on Musical_Instruments, and so does every past future.
    assert min(OLD_DATES) - CHECK_DATE >= 363


def test_reorder_sorts_by_score_and_keeps_ties_in_place():
    data = {"items": np.array(["a", "b", "c"]), "candidates": np.array([[0, 1, 2], [2, 1, 0]]), "users": np.array(["k"])}
    result = reorder(data, np.array([[0.1, 0.9, 0.1], [0.0, 0.0, 1.0]]), {"k": {"z"}, "new": set()})
    assert result == {"k": ["b", "a", "c"], "new": ["a", "c", "b"]}
