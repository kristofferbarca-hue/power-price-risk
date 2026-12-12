"""Test the risk measures on numbers where we know the answer."""

import numpy as np
import pandas as pd
import pytest

from elpris.risk import (
    daily_losses,
    ewma_volatility,
    expected_shortfall,
    filtered_risk,
    value_at_risk,
)


def test_risk_of_the_losses_1_to_100():
    losses = pd.Series(range(1, 101))

    # Five of the 100 losses (96 to 100) are above the VaR, and their average is 98.
    assert value_at_risk(losses, 0.95) == pytest.approx(95.05)
    assert expected_shortfall(losses, 0.95) == pytest.approx(98)


def test_loss_when_the_price_ends_below_the_forecast():
    hours = pd.DataFrame(
        {
            "hour_dk": [
                "2025-01-01T00:00:00",
                "2025-01-01T01:00:00",
                "2025-01-02T00:00:00",
            ],
            "price_eur": [50.0, 70.0, 90.0],
            "forecast": [60.0, 75.0, 80.0],
        }
    )

    losses = daily_losses(hours, "forecast")

    # 10 MW x (10 + 5) EUR is a loss. The next day earns 10 MW x 10 EUR, so the loss is negative.
    assert losses.tolist() == [150.0, -100.0]

    # The seller has the opposite position, so the first day earns and the second loses.
    assert daily_losses(hours, "forecast", "seller").tolist() == [-150.0, 100.0]


def test_volatility_does_not_use_the_loss_of_the_same_day():
    losses = pd.Series([1.0, -1.0, 1.0, -1.0])
    changed = losses.copy()
    changed.iloc[-1] = 100.0

    assert ewma_volatility(losses).iloc[-1] == ewma_volatility(changed).iloc[-1]
    assert np.isnan(ewma_volatility(losses).iloc[0])


def test_filtered_risk_follows_the_volatility():
    # Losses of size 1 for a long time, then size 3 for ten days
    losses = pd.Series([1.0, -1.0] * 200 + [3.0, -3.0] * 5)

    # The plain VaR of the last 365 days barely notices the ten days, but the filtered VaR does
    assert value_at_risk(losses.iloc[-365:], 0.95) == 1
    var, shortfall = filtered_risk(losses, 0.95)
    assert var > 1.5
    assert shortfall >= var
