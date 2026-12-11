"""Test that the walk-forward forecasts never see the prices they predict."""

import numpy as np
import pandas as pd

from elpris.models import PRICES, walk_forward


def test_forecasts_do_not_depend_on_future_prices():
    rng = np.random.default_rng(seed=1)
    days = pd.date_range("2025-01-01", "2025-03-01", inclusive="left")
    data = pd.DataFrame(rng.normal(80, 20, (len(days), len(PRICES))), columns=PRICES)
    data["hour_dk"] = days.strftime("%Y-%m-%dT12:00:00")
    data["area"] = "DK1"
    data["hour"] = 12
    data["weekday"] = days.day_of_week
    data["month"] = 1
    data["price_eur"] = data["price_1d"] + rng.normal(0, 5, len(days))
    before = walk_forward(data, PRICES, "2025-02-01", "2025-02-08")

    # Change every price from the first forecast day. The forecasts must stay the same.
    data.loc[data["hour_dk"] >= "2025-02-01", "price_eur"] = 9999.0
    after = walk_forward(data, PRICES, "2025-02-01", "2025-02-08")

    assert len(before) == 7
    pd.testing.assert_series_equal(before, after)