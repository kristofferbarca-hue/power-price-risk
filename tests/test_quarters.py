"""Test that the quarter-hour layer uses only what was known and keeps the hourly forecast."""

import numpy as np
import pandas as pd
import pytest

from elpris.quarters import (
    add_parts,
    forecast_quarters,
    hourly_slope,
    profile_before,
    quarter_forecast,
    walk_forward_weights,
    yesterday_quarters,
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
    start = pd.to_datetime(quarters["hour_utc"]) + pd.to_timedelta(
        quarters["quarter"] * 15, unit="m"
    )
    quarters["time_utc"] = start.dt.strftime("%Y-%m-%dT%H:%M:%S")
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


def test_profile_of_one_day_is_the_same_as_in_the_backtest():
    hours = make_hours(10)
    quarters = make_quarters(hours)
    backtest = add_parts(quarters, hours)
    backtest = backtest[backtest["day"] == "2025-11-09"]

    one_day = profile_before("2025-11-09", quarters)

    both = backtest.merge(
        one_day, on=["area", "hour", "quarter"], suffixes=("", "_one_day")
    )
    assert len(both) == 96
    assert np.allclose(both["profile"], both["profile_one_day"])
    # Without 7 whole days before it, there is no profile
    assert profile_before("2025-11-05", quarters).empty


def test_quarters_of_one_day_keep_the_hourly_forecast_and_follow_the_ramp():
    hours = make_hours(1)
    hours["lightgbm_cw"] = np.arange(24) * 10.0  # rises 10 every hour
    no_history = make_quarters(hours).iloc[:0]
    weights = {"lightgbm_cw": {"ramp": 1.0, "profile": 0.5}}

    result = forecast_quarters(hours, ["lightgbm_cw"], no_history, weights)

    assert len(result) == 96
    hourly = result.groupby("hour_utc")["lightgbm_cw"].mean().to_numpy()
    assert np.allclose(hourly, hours["lightgbm_cw"])
    # Quarter centres lie 3/8 and 1/8 of an hour from the centre of the hour
    noon = result[result["hour_utc"] == hours.loc[12, "hour_utc"]]["lightgbm_cw"]
    assert np.allclose(noon, 120 + 10 * np.array([-3, -1, 1, 3]) / 8)


def test_yesterday_uses_the_same_quarter_or_the_hourly_price_before():
    quarters = pd.DataFrame(
        {
            "time_utc": ["2025-10-01T10:15:00", "2025-10-02T10:15:00"],
            "hour_utc": ["2025-10-01T10:00:00", "2025-10-02T10:00:00"],
            "area": "DK1",
            "price_eur": [50.0, 70.0],
        }
    )
    hours = quarters[["hour_utc", "area"]].assign(yesterday=[40.0, 45.0])

    assert yesterday_quarters(quarters, hours).tolist() == [40.0, 50.0]
