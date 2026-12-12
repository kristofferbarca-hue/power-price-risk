"""Test that the build only fetches the days that are missing."""

import pandas as pd

from elpris.build import first_day_to_fetch
from elpris.database import save


def test_start_from_the_beginning_without_data(tmp_path):
    db_path = tmp_path / "test.db"

    assert (
        first_day_to_fetch("DayAheadPrices", "TimeUTC", "2025-10-01", db_path)
        == "2025-10-01"
    )


def test_start_two_days_before_the_last_stored_day(tmp_path):
    db_path = tmp_path / "test.db"
    stored = pd.DataFrame(
        {
            "TimeUTC": ["2026-12-10T22:45:00", "2026-12-11T22:45:00"],
            "PriceArea": "DK1",
            "DayAheadPriceEUR": [80.0, 90.0],
        }
    )
    save(stored, "DayAheadPrices", key=["TimeUTC", "PriceArea"], db_path=db_path)

    assert (
        first_day_to_fetch("DayAheadPrices", "TimeUTC", "2025-10-01", db_path)
        == "2026-12-09"
    )
    # Never earlier than the start, even if the stored data is older
    assert (
        first_day_to_fetch("DayAheadPrices", "TimeUTC", "2026-12-10", db_path)
        == "2026-12-10"
    )
