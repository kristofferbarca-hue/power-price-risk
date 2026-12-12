"""Store data in a local SQLite database."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).parents[2] / "data" / "elpris.db"


def save(df: pd.DataFrame, table: str, key: list[str], db_path: Path = DB_PATH) -> None:
    """Save rows to a table, replacing rows that have the same key."""
    columns = ", ".join(df.columns)
    placeholders = ", ".join("?" for _ in df.columns)

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ({columns}, PRIMARY KEY ({', '.join(key)}))"
        )
        conn.executemany(
            f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})",
            df.itertuples(index=False, name=None),
        )


def query(sql: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Run a SQL query and return the result."""
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def run_script(path: Path, db_path: Path = DB_PATH) -> None:
    """Run all statements in a SQL file."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(path.read_text())


def latest(table: str, column: str, db_path: Path = DB_PATH) -> str | None:
    """The largest value in a column, or None if the table does not exist yet."""
    with closing(sqlite3.connect(db_path)) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        if exists is None:
            return None
        return conn.execute(f"SELECT MAX({column}) FROM {table}").fetchone()[0]
