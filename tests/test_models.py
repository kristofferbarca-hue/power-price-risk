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
