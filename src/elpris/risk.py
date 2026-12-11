"""Value at Risk and Expected Shortfall for a 10 MW position: python -m elpris.risk"""

import numpy as np
import pandas as pd

from elpris.baseline import TEST_END
from elpris.database import query
from elpris.models import MODELS, walk_forward

MW = 10
WINDOW = 365  # number of past days behind each risk estimate


def daily_losses(hours: pd.DataFrame, model: str) -> pd.Series:
    """Loss in EUR per day when we buy at the forecast and sell at the spot price.

    A positive number is a loss. Summing the hours also handles days with 23 or 25 hours.
    """
    loss = (hours[model] - hours["price_eur"]) * MW
    return loss.groupby(hours["hour_dk"].str[:10]).sum()


def value_at_risk(losses: pd.Series, level: float) -> float:
    """The loss that is not exceeded on a share of the days equal to level."""
    return float(np.quantile(losses, level))


def expected_shortfall(losses: pd.Series, level: float) -> float:
    """The average loss on the days that are at least as bad as the Value at Risk."""
    return float(losses[losses >= value_at_risk(losses, level)].mean())


if __name__ == "__main__":
    make_model, columns, groups = MODELS["ridge_a"]
    data = query("SELECT * FROM features WHERE area = 'DK1'")
    data = data.dropna(subset=columns)
    start = str((pd.Timestamp(TEST_END) - pd.Timedelta(days=WINDOW)).date())
    data["ridge_a"] = walk_forward(data, make_model, columns, groups, start, TEST_END)

    losses = daily_losses(data.dropna(subset="ridge_a"), "ridge_a")
    print(f"{len(losses)} days from {losses.index[0]} to {losses.index[-1]}")
    for level in [0.95, 0.99]:
        var = value_at_risk(losses, level)
        shortfall = expected_shortfall(losses, level)
        print(f"{level:.0%}: VaR {var:,.0f} EUR, Expected Shortfall {shortfall:,.0f} EUR")