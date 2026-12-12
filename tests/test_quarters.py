"""Test that the quarter-hour layer uses only what was known and keeps the hourly forecast."""

import numpy as np
import pandas as pd
import pytest

from elpris.quarters import (
    add_parts,
    hourly_slope,
    quarter_forecast,
    walk_forward_weights,
)


def make_hours(days: int) -> pd.DataFrame:
    """Hourly forecasts for DK1 on whole days without clock changes."""
    hour_utc = pd.date_range("2025-10-31T23:00", periods=24 * days, freq="h")
    hour_dk = hour_utc + pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "hour_utc": hour_utc.strftime("%Y-%m-%dT%H:00:00"),
            "hour_dk": hour_dk.strftime("%Y-%m-%dT%H:00:00"),
            "area": "DK1",
            "lightgbm_cw": np.random.default_rng(0).normal(100, 20, len(hour_utc)),
        }
    )


def make_quarters(hours: pd.DataFrame) -> pd.DataFrame:
    """Four quarter prices per hour that rise through the hour."""
    quarters = hours[["hour_utc", "area"]].loc[hours.index.repeat(4)]
    quarters["quarter"] = np.tile(range(4), len(hours))
    noise = np.random.default_rng(1).normal(0, 3, len(quarters))
    quarters["price_eur"] = 90 + 4 * quarters["quarter"] + noise
    return quarters.reset_index(drop=True)


def test_slope_does_not_use_the_next_day():
    hours = make_hours(2)
    changed = hours.copy()
    changed.loc[24, "lightgbm_cw"] = 1000  # first hour of the next day

    # The last hour of the first day only looks back
    assert (
        hourly_slope(hours, "lightgbm_cw")[23]
        == hourly_slope(changed, "lightgbm_cw")[23]
    )
    assert hourly_slope(hours, "lightgbm_cw")[23] == pytest.approx(
        hours.loc[23, "lightgbm_cw"] - hours.loc[22, "lightgbm_cw"]
    )


def test_profile_does_not_use_the_same_day():
    hours = make_hours(10)
    quarters = make_quarters(hours)
    changed = quarters.copy()
    last_day = changed["hour_utc"] >= "2025-11-09T23"
    changed.loc[last_day, "price_eur"] *= 5

    profile = add_parts(quarters, hours)["profile"]
    # The first 7 days have no full history, and the last day is not used for itself
    assert profile.iloc[: 4 * 24 * 7].isna().all()
    assert profile.equals(add_parts(changed, hours)["profile"])


def test_layer_keeps_the_hourly_forecast():
    hours = make_hours(40)
    data = add_parts(make_quarters(hours), hours)
    weights = walk_forward_weights(data, "2025-11-01", "2025-12-11")
    data["quarters"] = quarter_forecast(data, weights)

    # Weights only from the day where 21 days with both parts lie behind it
    assert weights["week"].min() >= "2025-11-29"
    # The prices rise through the hour, which the profile learns
    assert weights["profile"].iloc[-1] > 0.5

    fitted = data.dropna(subset=["quarters"])
    hourly = fitted.groupby("hour_utc")[["quarters", "lightgbm_cw"]].mean()
    assert np.allclose(hourly["quarters"], hourly["lightgbm_cw"])
