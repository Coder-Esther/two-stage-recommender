"""Check the evaluation on tiny made-up data where we know the answers."""

import pytest

import baselines
from evaluate import by_history_size, by_time, final_system, is_yes
from test_baselines import DAY, FUTURE, TRAIN, open_tiny

# Validation covers days 100 and 101, and test covers days 102 to 104.


def open_exam(folder, exam, days_back=0):
    if not folder.exists():
        open_tiny(folder, TRAIN + FUTURE).close()
    return baselines.connect(folder / "tiny.duckdb", days_back, exam)


def days(con, table):
    return sorted({day for (day,) in con.execute(f"SELECT epoch_ms(reviewed_at) // {DAY} FROM {table}").fetchall()})


def test_each_exam_has_the_right_past_and_future(tmp_path):
    folder = tmp_path / "tiny"
    with open_exam(folder, "val") as con:
        assert (max(days(con, "train")), days(con, "future")) == (99, [100, 101])
    with open_exam(folder, "test") as con:
        assert (max(days(con, "train")), days(con, "future")) == (101, [102, 103, 104])
    with open_exam(folder, "old") as con:  # old models, but the same answers as test
        assert (max(days(con, "train")), days(con, "future")) == (99, [102, 103, 104])


def test_past_dates_for_test_never_use_test_answers(tmp_path):
    folder = tmp_path / "tiny"
    with open_exam(folder, "test", days_back=2) as con:
        assert (max(days(con, "train")), days(con, "future")) == (99, [100, 101])
    with pytest.raises(ValueError, match="overlap"):
        open_exam(folder, "test", days_back=1)


def test_final_system_uses_popularity_only_for_new_users():
    ranked, popular = {"k": ["r"], "n": ["r"]}, {"k": ["p"], "n": ["p"]}
    assert final_system(ranked, popular, {"k": {"x"}, "n": set()}) == {"k": ["r"], "n": ["p"]}


def test_yes_needs_every_seed_above_zero():
    assert is_yes([(0.2, 0.1, 0.3), (0.2, 0.05, 0.3)])
    assert not is_yes([(0.2, 0.1, 0.3), (0.2, -0.01, 0.4)])


def test_every_user_lands_in_one_history_slice():
    truth = {"all": {f"u{n}": {"a"} for n in (0, 1, 3, 9, 10, 50)}}
    history = {f"u{n}": set(range(n)) for n in (0, 1, 3, 9, 10, 50)}
    slices = {name: sorted(users) for name, users in by_history_size(truth, history)}
    assert slices == {
        "0 reviews": ["u0"], "1 reviews": ["u1"], "2 to 4 reviews": ["u3"],
        "5 to 9 reviews": ["u9"], "10 or more reviews": ["u10", "u50"],
    }


def test_time_slices_count_days_since_training(tmp_path):
    with open_exam(tmp_path / "tiny", "old") as con:
        # Training stopped on day 100, so test days 102 to 104 are all in the first block.
        assert [name for name, _ in by_time(con)] == ["day 0 to 89"]
