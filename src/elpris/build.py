"""Build the database from scratch: python -m elpris.build"""

from datetime import date, timedelta
from pathlib import Path

from elpris.database import query, run_script, save
from elpris.fetch import fetch_dataset
from elpris.jao import GO_LIVE, fetch_max_net_pos

SQL_DIR = Path(__file__).parents[2] / "sql"

START = "2023-01-01"
SWITCH = "2025-10-01"  # Elspotprices ends and DayAheadPrices begins


def build() -> None:
    """Fetch prices and forecasts and combine them into hourly tables."""
    end = str(date.today() + timedelta(days=2))  # includes tomorrow, if published

    old = fetch_dataset("Elspotprices", START, SWITCH)
    save(old, "Elspotprices", key=["HourUTC", "PriceArea"])

    new = fetch_dataset("DayAheadPrices", SWITCH, end)
    save(new, "DayAheadPrices", key=["TimeUTC", "PriceArea"])

    forecasts = fetch_dataset("Forecasts_Hour", START, end)
    save(forecasts, "Forecasts_Hour", key=["HourUTC", "PriceArea", "ForecastType"])

    flow_based = fetch_max_net_pos(GO_LIVE, end).drop(columns=["id", "lastModifiedOn"])
    save(flow_based, "maxNetPos", key=["dateTimeUtc"])

    run_script(SQL_DIR / "create_prices.sql")
    run_script(SQL_DIR / "create_features.sql")

if __name__ == "__main__":
    build()
    print(
        query("""
            SELECT area, COUNT(*) AS hours, MIN(hour_dk) AS first, MAX(hour_dk) AS last
            FROM prices
            GROUP BY area
        """)
    )