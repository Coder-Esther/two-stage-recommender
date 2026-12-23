"""Build the DuckDB warehouse for one Amazon Reviews category.

Usage: .venv\\Scripts\\python.exe src\\pipeline.py All_Beauty
"""

import argparse
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
WAREHOUSE_DIR = ROOT / "data" / "warehouse"
SQL_FILES = sorted((ROOT / "sql").glob("*.sql"))  # the number prefix sets the order

# Share of interactions before each cut-off: 80% train, 10% validation, 10% test.
TRAIN_FRACTION = 0.8
TRAIN_VAL_FRACTION = 0.9


def warehouse_path(category: str) -> Path:
    return WAREHOUSE_DIR / f"{category.lower()}.duckdb"


def build(category: str, raw_dir: Path, output: Path) -> None:
    reviews = raw_dir / f"{category}.jsonl"
    items = raw_dir / f"meta_{category}.jsonl"
    for path in (reviews, items):
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    # Build under a temporary name, so a failed run leaves the last good warehouse.
    building = output.with_name(output.name + ".building")
    building.unlink(missing_ok=True)

    # The limit leaves room for other programs. DuckDB spills to disk beyond it.
    with duckdb.connect(str(building), config={"memory_limit": "8GB"}) as con:
        con.execute("SET VARIABLE reviews_path = ?", [str(reviews)])
        con.execute("SET VARIABLE items_path = ?", [str(items)])
        con.execute("SET VARIABLE train_fraction = ?", [TRAIN_FRACTION])
        con.execute("SET VARIABLE train_val_fraction = ?", [TRAIN_VAL_FRACTION])
        for sql_file in SQL_FILES:
            print(f"Running {sql_file.name}")
            con.execute(sql_file.read_text(encoding="utf-8"))

    os.replace(building, output)


def print_summary(path: Path) -> None:
    with duckdb.connect(str(path), read_only=True) as con:
        print("\nTable rows")
        tables = con.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables ORDER BY 1"
        ).fetchall()
        for (table,) in tables:
            rows = con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]
            print(f"  {table:<30}{rows:>10,}")

        print("\nSplits (known = already seen in train)")
        print(f"  {'split':<7}{'first':<12}{'last':<12}{'rows':>11}{'known user':>12}{'known item':>12}{'both':>12}")
        splits = con.execute("""
            SELECT
                f.split, min(reviewed_at)::DATE, max(reviewed_at)::DATE, count(*),
                count(*) FILTER (u.first_split = 'train'),
                count(*) FILTER (i.first_split = 'train'),
                count(*) FILTER (u.first_split = 'train' AND i.first_split = 'train')
            FROM warehouse.fact_interactions f
            JOIN warehouse.dim_users u USING (user_id)
            JOIN warehouse.dim_items i USING (item_id)
            GROUP BY f.split
            ORDER BY 2
        """).fetchall()
        for split, first, last, rows, user, item, both in splits:
            print(f"  {split:<7}{first!s:<12}{last!s:<12}{rows:>11,}{user:>12,}{item:>12,}{both:>12,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", help="for example All_Beauty")
    category = parser.parse_args().category
    build(category, RAW_DIR, warehouse_path(category))
    print_summary(warehouse_path(category))
