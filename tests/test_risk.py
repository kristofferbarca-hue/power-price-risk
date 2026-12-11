"""Test the risk measures on numbers where we know the answer."""

import pandas as pd
import pytest

from elpris.risk import daily_losses, expected_shortfall, value_at_risk


def test_risk_of_the_losses_1_to_100():
    losses = pd.Series(range(1, 101))

    # Five of the 100 losses (96 to 100) are above the VaR, and their average is 98.
    assert value_at_risk(losses, 0.95) == pytest.approx(95.05)
    assert expected_shortfall(losses, 0.95) == pytest.approx(98)


def test_loss_when_the_price_ends_below_the_forecast():
    hours = pd.DataFrame(
        {
            "hour_dk": ["2025-01-01T00:00:00", "2025-01-01T01:00:00", "2025-01-02T00:00:00"],
            "price_eur": [50.0, 70.0, 90.0],
            "forecast": [60.0, 75.0, 80.0],
        }
    )

    losses = daily_losses(hours, "forecast")

    # 10 MW x (10 + 5) EUR is a loss. The next day earns 10 MW x 10 EUR, so the loss is negative.
    assert losses.tolist() == [150.0, -100.0]