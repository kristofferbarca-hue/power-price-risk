"""Tests for the hourly price view, using small made-up datasets."""

import pandas as pd
import pytest

from elpris.build import SQL_DIR
from elpris.database import query, run_script, save

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


def make_prices(start: str, end: str, freq: str, time: str, price: str) -> pd.DataFrame:
    """Make prices for DK1 that repeat 10, 20, 30, 40."""
    times = pd.date_range(
        start, end, freq=freq, tz="Europe/Copenhagen", inclusive="left"
    )
    return pd.DataFrame(
        {
            f"{time}UTC": times.tz_convert("UTC").strftime(TIME_FORMAT),
            f"{time}DK": times.strftime(TIME_FORMAT),
            "PriceArea": "DK1",
            price: [10.0 * (i % 4 + 1) for i in range(len(times))],
        }
    )


@pytest.fixture
def db_path(tmp_path):
    """Database with hourly prices in March 2025 and quarter-hourly in October 2025."""
    path = tmp_path / "test.db"
    old = make_prices("2025-03-29", "2025-04-01", "1h", "Hour", "SpotPriceEUR")
    new = make_prices("2025-10-25", "2025-10-28", "15min", "Time", "DayAheadPriceEUR")

    for _ in range(2):  # saving twice must not create duplicates
        save(old, "Elspotprices", ["HourUTC", "PriceArea"], path)
        save(new, "DayAheadPrices", ["TimeUTC", "PriceArea"], path)

    run_script(SQL_DIR / "create_prices.sql", path)
    return path


@pytest.mark.parametrize(
    ("day", "hours"),
    [
        ("2025-03-29", 24),
        ("2025-03-30", 23),  # clocks go forward
        ("2025-10-25", 24),
        ("2025-10-26", 25),  # clocks go back
    ],
)
def test_hours_per_day(db_path, day, hours):
    prices = query(f"SELECT * FROM prices WHERE date(hour_dk) = '{day}'", db_path)
    assert len(prices) == hours


def test_quarters_become_hourly_average(db_path):
    prices = query("SELECT * FROM prices WHERE hour_dk >= '2025-10-25'", db_path)
    assert (prices["price_eur"] == 25).all()
