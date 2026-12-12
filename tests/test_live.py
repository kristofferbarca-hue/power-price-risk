"""Test the live check of the Open-Meteo forecasts without calling the API."""

import pandas as pd
import pytest

from elpris.live import compare_day, delivery_hours
from elpris.weather import weather_columns


@pytest.mark.parametrize(
    ("day", "hours"), [("2026-12-13", 24), ("2027-03-28", 23), ("2026-10-25", 25)]
)
def test_a_danish_day_has_23_24_or_25_hours(day, hours):
    assert len(delivery_hours(day)) == hours


def test_first_hour_of_a_winter_day_starts_the_evening_before_in_utc():
    assert str(delivery_hours("2026-12-13")[0]) == "2026-12-12 23:00:00+00:00"


def test_compare_counts_missing_and_changed_values():
    index = pd.Index(["2026-12-12T23:00:00", "2026-12-13T00:00:00"], name="hour_utc")
    columns = weather_columns()
    archive = pd.DataFrame(5.0, index=index, columns=columns)
    saved = archive.copy()
    saved.iloc[0, 0] = None  # not published at the time of the snapshot
    saved.iloc[1, 1] = 7.0  # changed in the archive afterwards
    saved.insert(0, "fetched_dk", "2026-12-12T09:30")

    result = compare_day(saved, archive)

    assert result["before_auction"]
    assert result["missing_live"] == 1
    assert result["missing_archive"] == 0
    assert result["largest_difference"] == 2.0
    assert result["share_equal"] == pytest.approx(1 - 1 / (2 * len(columns) - 1))
