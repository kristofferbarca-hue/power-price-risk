"""Tests that the baselines only use prices from earlier days."""

import pandas as pd

from elpris.baseline import load_baselines
from elpris.database import save

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


def test_baselines_use_the_right_day(tmp_path):
    # The price is the day of the month, so a forecast shows which day it came from.
    # The clocks go back on 26 October 2025, which has 25 hours.
    db_path = tmp_path / "test.db"
    times = pd.date_range(
        "2025-10-01", "2025-11-01", freq="1h", tz="Europe/Copenhagen", inclusive="left"
    )
    prices = pd.DataFrame(
        {
            "hour_utc": times.tz_convert("UTC").strftime(TIME_FORMAT),
            "hour_dk": times.strftime(TIME_FORMAT),
            "area": "DK1",
            "price_eur": times.day.astype(float),
        }
    )
    save(prices, "prices", ["hour_utc", "area"], db_path)

    day = load_baselines("2025-10-20", "2025-10-27", db_path)

    assert len(day) == 7 * 24 + 1
    assert (day["yesterday"] == day["price_eur"] - 1).all()
    assert (day["last_week"] < day["price_eur"]).all()
