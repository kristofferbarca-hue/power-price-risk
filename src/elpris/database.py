"""Store data in a local SQLite database."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from elpris.fetch import fetch_dataset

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


if __name__ == "__main__":
    prices = fetch_dataset("DayAheadPrices", "2026-12-01", "2026-12-08")
    save(prices, "DayAheadPrices", key=["TimeUTC", "PriceArea"])
    print(query("SELECT PriceArea, COUNT(*) AS n FROM DayAheadPrices GROUP BY PriceArea"))