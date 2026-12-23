"""Check the real warehouses. Run src/pipeline.py first."""

import duckdb
import pytest

from pipeline import warehouse_path

CATEGORIES = ["All_Beauty", "Musical_Instruments"]


@pytest.fixture(scope="module", params=CATEGORIES)
def con(request):
    path = warehouse_path(request.param)
    if not path.exists():
        pytest.skip(f"{request.param} has not been built")
    with duckdb.connect(str(path), read_only=True) as connection:
        yield connection


def value(con, sql):
    return con.execute(sql).fetchall()[0][0]


@pytest.mark.parametrize("table, key", [
    ("fact_interactions", "(user_id, item_id)"),
    ("snapshot_reviews", "(user_id, item_id)"),
    ("dim_users", "user_id"),
    ("dim_items", "item_id"),
    ("snapshot_items", "item_id"),
])
def test_keys_are_unique(con, table, key):
    assert value(con, f"SELECT count(*) - count(DISTINCT {key}) FROM warehouse.{table}") == 0


@pytest.mark.parametrize("column", ["user_id", "item_id", "reviewed_at", "rating", "verified_purchase"])
def test_no_missing_values(con, column):
    # A key missing from the raw file would show up here as NULLs.
    assert value(con, f"SELECT count(*) FROM warehouse.fact_interactions WHERE {column} IS NULL") == 0


@pytest.mark.parametrize("dim, key", [("dim_users", "user_id"), ("dim_items", "item_id")])
def test_every_interaction_has_a_match(con, dim, key):
    assert value(con, f"SELECT count(*) FROM warehouse.fact_interactions ANTI JOIN warehouse.{dim} USING ({key})") == 0


def test_row_counts_agree_between_layers(con):
    pairs = value(con, "SELECT count(DISTINCT (user_id, parent_asin)) FROM staging.reviews")
    assert pairs == value(con, "SELECT count(*) FROM clean.reviews")
    assert pairs == value(con, "SELECT count(*) FROM warehouse.fact_interactions")
    raw_items = value(con, "SELECT count(*) FROM staging.items")
    assert raw_items == value(con, "SELECT count(*) FROM warehouse.dim_items")


def test_ratings_are_1_to_5(con):
    assert value(con, "SELECT count(*) FROM warehouse.fact_interactions WHERE rating NOT IN (1, 2, 3, 4, 5)") == 0


def test_splits_do_not_overlap_in_time(con):
    spans = dict(
        (split, (first, last)) for split, first, last in con.execute(
            "SELECT split, min(reviewed_at), max(reviewed_at) FROM warehouse.fact_interactions GROUP BY split"
        ).fetchall()
    )
    assert set(spans) == {"train", "val", "test"}
    assert spans["train"][1] < spans["val"][0]
    assert spans["val"][1] < spans["test"][0]


def test_leaky_columns_stay_in_snapshot_tables(con):
    leaky = {"average_rating", "rating_number", "price", "helpful_vote", "is_discontinued", "best_sellers_rank"}
    columns = con.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'warehouse' AND table_name NOT LIKE 'snapshot_%'
    """).fetchall()
    assert not leaky & {name for (name,) in columns}
    assert value(con, "SELECT count(*) FROM warehouse.dim_items WHERE details::VARCHAR LIKE '%Is Discontinued By Manufacturer%'") == 0
