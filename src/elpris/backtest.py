"""Backtest the Value at Risk with a Kupiec test: python -m elpris.backtest"""

import pandas as pd
from scipy.stats import binom, chi2

from elpris.baseline import TEST_END, TEST_START
from elpris.database import query
from elpris.models import MODELS, walk_forward
from elpris.risk import WINDOW, daily_losses


def rolling_var(losses: pd.Series, level: float, window: int = WINDOW) -> pd.Series:
    """Value at Risk for each day, based only on the losses of the days before it."""
    return losses.rolling(window).quantile(level).shift(1)


def kupiec_p_value(exceedances: int, days: int, level: float) -> float:
    """Probability of a deviation at least this large if the VaR level is correct.

    Below 0.05 we reject that the share of exceedances is 1 - level.
    """
    expected = binom.logpmf(exceedances, days, 1 - level)
    observed = binom.logpmf(exceedances, days, exceedances / days)
    return float(chi2.sf(2 * (observed - expected), df=1))


if __name__ == "__main__":
    make_model, columns, groups = MODELS["ridge_a"]
    data = query("SELECT * FROM features WHERE area = 'DK1'")
    data = data.dropna(subset=columns)

    # The first test day needs a full window of earlier forecast errors.
    start = str((pd.Timestamp(TEST_START) - pd.Timedelta(days=WINDOW)).date())
    data["ridge_a"] = walk_forward(data, make_model, columns, groups, start, TEST_END)
    data["yesterday"] = data["price_1d"]  # historical simulation: past daily price changes
    data = data.dropna(subset="ridge_a")

    rows = []
    for model in ["ridge_a", "yesterday"]:
        losses = daily_losses(data, model)
        for level in [0.95, 0.99]:
            var = rolling_var(losses, level)[TEST_START:]
            exceeded = losses[TEST_START:] > var
            rows.append(
                {
                    "model": model,
                    "level": level,
                    "average_var": round(var.mean()),
                    "days": len(var),
                    "expected": round(len(var) * (1 - level), 1),
                    "exceeded": exceeded.sum(),
                    "p_value": round(kupiec_p_value(exceeded.sum(), len(var), level), 3),
                }
            )
    print(pd.DataFrame(rows).to_string(index=False))