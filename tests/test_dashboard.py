"""Test the numbers behind the dashboard and the data written into the page."""

import json

import numpy as np
import pandas as pd
import pytest

from elpris.backtest import var_by_day
from elpris.baseline import TEST_START
from elpris.dashboard import (
    CHART_MODELS,
    forecast_section,
    render,
    risk_section,
    trading_section,
)
from elpris.trade import DK1_FORECASTS, MARGIN_MODELS, daily_results, trade


def test_forecast_errors_per_model_and_day():
    hours = pd.DataFrame(
        {
            "hour_dk": [
                "2025-10-01T00:00:00",
                "2025-10-01T01:00:00",
                "2025-11-01T00:00:00",
            ],
            "hour_utc": [
                "2025-09-30T22:00:00",
                "2025-09-30T23:00:00",
                "2025-10-31T23:00:00",
            ],
            "area": "DK1",
            "price_eur": [100.0, 100.0, 100.0],
        }
    )
    for model in CHART_MODELS:
        hours[model] = [110.0, 90.0, 130.0]  # errors 10, 10 and 30
    hours["yesterday"] = [140.0, 60.0, 160.0]  # errors 40, 40 and 60

    quarters = hours.loc[[0, 0]].assign(quarter=[0, 3], price_eur=[96.0, 104.0])
    quarters = quarters.reset_index(drop=True)

    section = forecast_section(hours, quarters)
    area = section["hour"]["DK1"]

    assert area["days"] == ["2025-10-01", "2025-11-01"]
    assert area["rows"] == [2, 1]
    # Sums and not averages, so any period gets the right mean, also over days of 23 or 25 hours
    assert area["error_sums"]["lightgbm_gas"] == [20.0, 30.0]
    assert area["error_sums"]["yesterday"] == [80.0, 60.0]
    assert area["slot"] == [0, 1, 0]
    assert area["forecasts"]["lightgbm_gas"] == [110.0, 90.0, 130.0]
    # Quarter-hours are counted from midnight: 00:00 is slot 0 and 00:45 is slot 3
    quarter = section["quarter"]["DK1"]
    assert quarter["slot"] == [0, 3]
    assert quarter["price"] == [96.0, 104.0]
    assert quarter["error_sums"]["lightgbm_gas"] == [20.0]


def test_quarters_are_sorted_by_time():
    """The saved quarter forecasts are not in order, and the page relies on the order."""
    quarters = pd.DataFrame(
        {
            "hour_utc": ["2025-11-01T01:00:00", "2025-11-01T00:00:00"] * 2,
            "hour_dk": ["2025-11-01T02:00:00", "2025-11-01T01:00:00"] * 2,
            "area": "DK1",
            "quarter": [1, 1, 0, 0],
            "price_eur": [4.0, 2.0, 3.0, 1.0],
        }
    )
    for model in CHART_MODELS:
        quarters[model] = 0.0

    area = forecast_section(quarters, quarters)["quarter"]["DK1"]

    assert area["price"] == [1.0, 2.0, 3.0, 4.0]
    assert area["slot"] == [4, 5, 8, 9]


def test_risk_keeps_the_loss_and_var_of_every_day():
    days = [f"2025-10-{day:02d}" for day in range(1, 21)]
    rows = []
    for side in ["buyer", "seller"]:
        for number, day in enumerate(days):
            loss = 200.0 if number < 3 else 50.0  # three days above a VaR of 100
            rows.append(
                {
                    "day": day,
                    "model": "lightgbm_gas",
                    "side": side,
                    "loss": loss,
                    "plain_95%": 100.0,
                    "filtered_95%": 300.0,
                }
            )

    section = risk_section(pd.DataFrame(rows))

    assert section["days"] == days
    seller = section["series"]["lightgbm_gas"]["seller"]
    assert seller["loss"] == [200.0] * 3 + [50.0] * 17
    assert seller["plain_95%"] == [100.0] * 20


def test_var_by_day_starts_at_the_test_period_with_one_row_per_model_and_side():
    days = pd.date_range(pd.Timestamp(TEST_START) - pd.Timedelta(days=400), periods=420)
    hour_dk = days.strftime("%Y-%m-%dT00:00:00")
    random = np.random.default_rng(1)
    hours = pd.DataFrame(
        {
            "hour_dk": hour_dk,
            "price_eur": 100.0,
            "model_a": 100 + random.normal(0, 10, len(days)),
        }
    )

    table = var_by_day(hours, ["model_a"])

    assert table["day"].min() == TEST_START
    assert len(table) == 2 * 20  # buyer and seller, 20 days from the test start
    assert table[["plain_95%", "filtered_99%"]].notna().all().all()


def test_daily_results_add_up_to_the_trades_and_include_the_margins():
    hours = pd.DataFrame(
        {
            "hour_utc": [
                "2025-10-01T00:00:00",
                "2025-10-01T01:00:00",
                "2025-10-02T00:00:00",
            ],
            "hour_dk": [
                "2025-10-01T02:00:00",
                "2025-10-01T03:00:00",
                "2025-10-02T02:00:00",
            ],
            "dk1": [50.0, 60.0, 80.0],
            "gb": [70.0, 90.0, 60.0],
            "gb_yesterday": [65.0, 80.0, 70.0],
            "capacity_to_gb": [5.0, 12.0, 30.0],
            "capacity_to_dk1": [0.0, 0.0, 3.0],
        }
    )
    for forecast in DK1_FORECASTS:
        hours[forecast] = hours["dk1"] + 2.0
    chosen = {
        (model, column): 5.0
        for model in MARGIN_MODELS
        for column in ["gb", "gb_yesterday"]
    }

    results = daily_results(hours, chosen)

    expected = trade(hours, hours["lightgbm_gas"], hours["gb"], loss=0.0, cbam=0.0)[
        "result"
    ].sum()
    rows = results.query(
        "british == 'known' and costs == 'none' and forecast == 'lightgbm_gas' and margin == 0"
    )
    assert rows["result"].sum() == pytest.approx(expected)
    assert set(results["costs"]) == {"none", "losses", "cbam 1.70", "cbam 6.19"}
    assert set(results.loc[results["margin"] > 0, "forecast"]) == set(MARGIN_MODELS)


def test_trading_keeps_every_day_and_the_margins_apart():
    trading = pd.DataFrame(
        {
            "day": ["2025-10-01", "2025-10-02", "2025-10-01", "2025-10-02"],
            "british": "known",
            "costs": "losses",
            "forecast": "lightgbm_gas",
            "margin": [0.0, 0.0, 17.0, 17.0],
            "result": [10.0, -4.0, 3.0, 2.0],
            "won": [5, 6, 1, 1],
        }
    )

    section = trading_section(trading)

    daily = section["daily"]["known"]["losses"]
    assert daily["lightgbm_gas"] == {"result": [10.0, -4.0], "won": [5, 6]}
    assert daily["lightgbm_gas margin"] == {"result": [3.0, 2.0], "won": [1, 1]}
    assert section["chosen"]["lightgbm_gas"]["known"] == 17.0


def test_the_data_cannot_close_the_script_tag_and_nan_becomes_null(tmp_path):
    template = tmp_path / "page.html"
    template.write_text("<script>const DATA = /*DATA*/null;</script>")

    page = render(
        {"name": "</script><b>", "values": [np.float64("nan"), np.int64(3)]}, template
    )

    payload = page.removeprefix("<script>const DATA = ").removesuffix(";</script>")
    assert "</script><b>" not in payload
    assert json.loads(payload) == {"name": "</script><b>", "values": [None, 3]}
