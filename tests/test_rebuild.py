"""Rebuild from the raw files and check that nothing changes. The slowest test."""

import duckdb

from pipeline import RAW_DIR, build, warehouse_path

CATEGORY = "All_Beauty"


def fingerprints(path):
    """Row count and content hash per table. Adding hashes ignores row order."""
    with duckdb.connect(str(path), read_only=True) as con:
        tables = con.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables"
        ).fetchall()
        return {
            table: con.execute(f"SELECT count(*), sum(hash(t)::HUGEINT) FROM {table} AS t").fetchall()
            for (table,) in tables
        }


def test_rebuild_gives_the_same_warehouse(tmp_path):
    build(CATEGORY, RAW_DIR, tmp_path / "again.duckdb")
    assert fingerprints(tmp_path / "again.duckdb") == fingerprints(warehouse_path(CATEGORY))
