"""Test that the walk-forward forecasts never see the prices they predict."""

import numpy as np
import pandas as pd
import pytest

from elpris.holidays import add_holidays
from elpris.models import (
    FLOW_BASED,
    MODELS,
    NEIGHBOURS,
    OPEN_METEO,
    PRICES,
    RelativeToGasCost,
    correct_by_hour,
    forecast,
    forecasts_with_raw,
    recency_weights,
    walk_forward,
)


def random_data() -> pd.DataFrame:
    """One price a day at 12:00 from January to May 2025, with random features."""
    rng = np.random.default_rng(seed=1)
    days = pd.date_range("2025-01-01", "2025-06-01", inclusive="left")
    columns_in_data = PRICES + NEIGHBOURS + FLOW_BASED + OPEN_METEO
    data = pd.DataFrame(
        rng.normal(80, 20, (len(days), len(columns_in_data))), columns=columns_in_data
    )
    data["hour_dk"] = days.strftime("%Y-%m-%dT12:00:00")
    data["area"] = "DK1"
    data["hour"] = 12
    data["weekday"] = days.day_of_week
    data["month"] = days.month
    data["price_eur"] = data["price_1d"] + rng.normal(0, 5, len(days))
    return add_holidays(data)


@pytest.mark.parametrize(
    "name",
    ["ridge_a", "lightgbm_a", "ridge_n", "lightgbm_n", "lightgbm_c", "lightgbm_cw"],
)
def test_forecasts_do_not_depend_on_future_prices(name):
    make_model, columns, groups = MODELS[name]
    data = random_data()
    before = walk_forward(data, make_model, columns, groups, "2025-05-01", "2025-05-08")

    # Change every price from the first forecast day. The forecasts must stay the same.
    data.loc[data["hour_dk"] >= "2025-05-01", "price_eur"] = 9999.0
    after = walk_forward(data, make_model, columns, groups, "2025-05-01", "2025-05-08")

    assert len(before) == 7
    assert before.nunique() > 1
    pd.testing.assert_series_equal(before, after)


def test_forecasts_do_not_depend_on_the_number_of_cores():
    make_model, columns, groups = MODELS["lightgbm_cw"]
    data = random_data()
    one = walk_forward(
        data, make_model, columns, groups, "2025-04-01", "2025-05-01", n_jobs=1
    )
    all_cores = walk_forward(
        data, make_model, columns, groups, "2025-04-01", "2025-05-01", n_jobs=-1
    )

    pd.testing.assert_series_equal(one.sort_index(), all_cores.sort_index())


def test_recency_weights_halve_every_half_life():
    dates = pd.Series(
        ["2025-01-01T05:00:00", "2025-03-02T00:00:00", "2025-05-01T23:00:00"]
    )
    # 120 and 60 days before the last day, with a half-life of 60 days
    assert recency_weights(dates, 60).tolist() == pytest.approx([0.25, 0.5, 1.0])


def test_relative_to_gas_cost_follows_a_new_cost_level():
    # The price is always twice the gas plant cost, but the test cost is far above the training costs
    train = pd.DataFrame({"gas_plant_cost": np.linspace(50, 100, 400)})
    test = pd.DataFrame({"gas_plant_cost": [200.0, 300.0]})

    model = RelativeToGasCost().fit(train, 2 * train["gas_plant_cost"])

    assert model.predict(test) == pytest.approx([400.0, 600.0])


def make_rows(days: int) -> pd.DataFrame:
    """Forecasts that are 20 too low at 19:00 and right in all other hours."""
    hour_dk = pd.date_range("2025-11-01", periods=24 * days, freq="h")
    rows = pd.DataFrame(
        {
            "hour_dk": hour_dk.strftime("%Y-%m-%dT%H:00:00"),
            "area": "DK1",
            "price_eur": 100.0,
            "model": np.where(hour_dk.hour == 19, 80.0, 100.0),
        }
    )
    return pd.concat([rows, rows.assign(area="DK2", model=100.0)], ignore_index=True)


def test_half_of_the_error_in_the_same_hour_and_area_is_removed():
    rows = make_rows(40)

    corrected = correct_by_hour(rows, "model", days=28, strength=0.5)

    evening = rows["hour_dk"].str[11:13] == "19"
    dk1 = rows["area"] == "DK1"
    values = corrected[evening & dk1].to_numpy()
    assert np.allclose(values[:14], 80)  # too few days with errors yet
    assert np.allclose(values[14:], 90)
    assert np.allclose(corrected[~(evening & dk1)], 100)


def test_the_correction_does_not_use_the_delivery_day_or_later():
    rows = make_rows(40)
    changed = rows.copy()
    late = changed["hour_dk"] >= "2025-12-05"
    changed.loc[late, "price_eur"] = 500.0

    before = correct_by_hour(rows, "model")
    after = correct_by_hour(changed, "model")

    known = rows["hour_dk"] < "2025-12-06"  # includes the first day that changed
    assert np.allclose(before[known], after[known])
    assert not np.allclose(before[~known], after[~known])


@pytest.mark.parametrize("name", ["lightgbm_cw", "lightgbm_c"])
def test_corrected_forecasts_do_not_depend_on_the_prices_of_the_day(name):
    data = random_data()
    before = forecast(data, name, "2025-05-01", "2025-05-08")
    data.loc[data["hour_dk"] >= "2025-05-04", "price_eur"] = 9999.0
    after = forecast(data, name, "2025-05-01", "2025-05-08")

    # Up to and including the first changed day, as its price is not known when it is forecast
    assert len(before) == 7
    pd.testing.assert_series_equal(before.iloc[:4], after.iloc[:4])


def test_only_the_chosen_models_are_corrected_and_the_weeks_stay_the_same():
    data = random_data()
    make_model, columns, groups = MODELS["lightgbm_cw"]
    plain = walk_forward(data, make_model, columns, groups, "2025-05-01", "2025-05-08")

    cw = forecasts_with_raw(data, "lightgbm_cw", "2025-05-01", "2025-05-08")
    c = forecasts_with_raw(data, "lightgbm_c", "2025-05-01", "2025-05-08")

    assert np.allclose(cw["raw"], plain)
    assert not np.allclose(cw["forecast"], cw["raw"])
    assert np.allclose(c["forecast"], c["raw"])
