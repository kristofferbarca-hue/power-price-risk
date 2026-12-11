"""Build the database from scratch: python -m elpris.build"""

from datetime import date, timedelta
from pathlib import Path

from elpris.database import query, run_script, save
from elpris.fetch import fetch_dataset

SQL_DIR = Path(__file__).parents[2] / "sql"

START = "2023-01-01"
SWITCH = "2025-10-01"  # Elspotprices ends and DayAheadPrices begins


def build() -> None:
    """Fetch all prices and combine them into one hourly view."""
    end = str(date.today() + timedelta(days=2))  # includes tomorrow, if published

    old = fetch_dataset("Elspotprices", START, SWITCH)
    save(old, "Elspotprices", key=["HourUTC", "PriceArea"])

    new = fetch_dataset("DayAheadPrices", SWITCH, end)
    save(new, "DayAheadPrices", key=["TimeUTC", "PriceArea"])

    run_script(SQL_DIR / "create_prices.sql")


if __name__ == "__main__":
    build()
    print(
        query("""
            SELECT area, COUNT(*) AS hours, MIN(hour_dk) AS first, MAX(hour_dk) AS last
            FROM prices
            GROUP BY area
        """)
    )