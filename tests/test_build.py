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


def failing_steps(error: Exception) -> tuple[list, list[str]]:
    """Three steps where the middle one fails, and a list of the steps that ran."""
    ran = []

    def fails():
        raise error

    steps = [
        ("DayAheadPrices", lambda: ran.append("DayAheadPrices")),
        ("viking_auctions", fails),
        ("gas_prices", lambda: ran.append("gas_prices")),
    ]
    return steps, ran


def test_a_source_that_may_fail_is_skipped(monkeypatch):
    import requests

    from elpris import build as build_module

    monkeypatch.setattr(build_module, "run_script", lambda path: None)
    # The empty answer from JAO on 14 December 2026
    steps, ran = failing_steps(
        requests.exceptions.JSONDecodeError("Expecting value", "", 0)
    )

    failed = build_module.build(may_fail=build_module.NOT_NEEDED_FOR_LIVE, steps=steps)

    assert failed == ["viking_auctions"]
    assert ran == ["DayAheadPrices", "gas_prices"]


def test_other_failures_stop_the_build(monkeypatch):
    import pytest
    import requests

    from elpris import build as build_module

    monkeypatch.setattr(build_module, "run_script", lambda path: None)
    steps, _ = failing_steps(requests.ConnectionError("down"))

    # Without may_fail, as in python -m elpris.build, every failure stops it
    with pytest.raises(requests.ConnectionError):
        build_module.build(steps=steps)
    # A programming error is never skipped
    steps, _ = failing_steps(KeyError("hour_utc"))
    with pytest.raises(KeyError):
        build_module.build(may_fail=build_module.NOT_NEEDED_FOR_LIVE, steps=steps)


def test_the_live_forecasts_need_prices_weather_and_fuels():
    from elpris.build import NOT_NEEDED_FOR_LIVE, update_steps

    tables = {table for table, _ in update_steps()}
    assert NOT_NEEDED_FOR_LIVE < tables
    for needed in ["DayAheadPrices", "weather_forecasts", "gas_prices", "co2_auctions"]:
        assert needed not in NOT_NEEDED_FOR_LIVE
