"""Check the pipeline's logic on tiny made-up data where we know the answers."""

import json

import duckdb
import pytest

from pipeline import build


def review(user, item, timestamp, rating=5.0):
    return {
        "user_id": user, "parent_asin": item, "asin": item, "timestamp": timestamp,
        "rating": rating, "title": "t", "text": "x", "verified_purchase": True,
        "helpful_vote": 0,
    }


def item(item_id):
    return {
        "parent_asin": item_id, "main_category": "Test", "title": item_id, "store": None,
        "features": [], "description": [], "categories": [], "price": 1.0,
        "average_rating": 4.0, "rating_number": 3,
        "details": {"Brand": "B", "Is Discontinued By Manufacturer": "Yes"},
    }


def write_raw(folder, reviews, items):
    for name, rows in (("Tiny", reviews), ("meta_Tiny", items)):
        text = "\n".join(json.dumps(row) for row in rows)
        (folder / f"{name}.jsonl").write_text(text, encoding="utf-8")


@pytest.fixture
def con(tmp_path):
    # Ten user-item pairs at times 1 to 10, except that two share time 9.
    times = [1, 2, 3, 4, 5, 6, 7, 9, 9, 10]
    reviews = [review(f"u{n}", "a", time) for n, time in enumerate(times)]
    reviews.append(review("u0", "a", 8, rating=1.0))  # u0 reviews item a again later
    write_raw(tmp_path, reviews, [item("a"), item("never_reviewed")])
    build("Tiny", tmp_path, tmp_path / "tiny.duckdb")
    with duckdb.connect(str(tmp_path / "tiny.duckdb"), read_only=True) as connection:
        yield connection


def test_earliest_review_is_kept(con):
    rows = con.execute(
        "SELECT epoch_ms(reviewed_at), rating FROM warehouse.fact_interactions WHERE user_id = 'u0'"
    ).fetchall()
    assert rows == [(1, 5.0)]


def test_shared_timestamp_is_never_split(con):
    rows = con.execute(
        "SELECT DISTINCT split FROM warehouse.fact_interactions WHERE epoch_ms(reviewed_at) = 9"
    ).fetchall()
    assert len(rows) == 1


def test_unreviewed_item_is_kept(con):
    rows = con.execute(
        "SELECT first_split FROM warehouse.dim_items WHERE item_id = 'never_reviewed'"
    ).fetchall()
    assert rows == [(None,)]


def test_leaky_detail_moves_to_snapshot(con):
    details = con.execute("SELECT details FROM warehouse.dim_items").fetchall()
    assert all(json.loads(value) == {"Brand": "B"} for (value,) in details)
    snapshot = con.execute("SELECT is_discontinued FROM warehouse.snapshot_items").fetchall()
    assert snapshot == [("Yes",), ("Yes",)]


def test_text_prices_become_numbers(tmp_path):
    items = [{**item(name), "price": price} for name, price in (("a", "from 70.61"), ("b", "—"), ("c", 5.0), ("d", None))]
    write_raw(tmp_path, [review("u", "a", 1)], items)
    build("Tiny", tmp_path, tmp_path / "tiny.duckdb")
    with duckdb.connect(str(tmp_path / "tiny.duckdb"), read_only=True) as con:
        prices = con.execute("SELECT price FROM warehouse.snapshot_items ORDER BY item_id").fetchall()
    assert prices == [(70.61,), (None,), (5.0,), (None,)]


def test_failed_build_keeps_last_good_warehouse(tmp_path):
    output = tmp_path / "tiny.duckdb"
    write_raw(tmp_path, [review("u", "a", 1)], [item("a")])
    build("Tiny", tmp_path, output)
    before = output.read_bytes()

    write_raw(tmp_path, [review("u", "a", "not a number")], [item("a")])
    with pytest.raises(duckdb.Error):
        build("Tiny", tmp_path, output)
    assert output.read_bytes() == before
