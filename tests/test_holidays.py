"""Test the holiday calendar on known dates."""

from datetime import date

import pandas as pd

from elpris.holidays import add_holidays, danish_holidays, german_holidays


def test_movable_holidays_follow_easter():
    days = danish_holidays(2026)  # Easter Sunday was 5 April 2026
    assert date(2026, 4, 2) in days  # Maundy Thursday
    assert date(2026, 5, 14) in days  # Ascension
    assert date(2026, 5, 25) in days  # Whit Monday
    assert date(2026, 4, 2) not in german_holidays(2026)
    assert date(2026, 10, 3) in german_holidays(2026)


def test_great_prayer_day_was_abolished_in_2024():
    assert date(2023, 5, 5) in danish_holidays(2023)
    assert date(2024, 4, 26) not in danish_holidays(2024)


def test_add_holidays_marks_the_day_and_the_day_after():
    data = pd.DataFrame(
        {
            "hour_dk": [
                "2026-12-24T23:00:00",
                "2026-12-27T00:00:00",
                "2026-10-03T12:00:00",
            ]
        }
    )
    result = add_holidays(data)
    assert result["holiday_dk"].tolist() == [1, 0, 0]
    assert result["holiday_dk_1d"].tolist() == [0, 1, 0]
    assert result["holiday_de"].tolist() == [0, 0, 1]
