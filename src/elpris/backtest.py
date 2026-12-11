"""Backtest the Value at Risk with a Kupiec test: python -m elpris.backtest"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binom, chi2

from elpris.baseline import TEST_END, TEST_START
from elpris.database import query
from elpris.models import MODELS, walk_forward
from elpris.risk import WINDOW, daily_losses

FIGURE_PATH = Path(__file__).parents[2] / "figures" / "var_backtest.png"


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


def plot_backtest(losses: pd.Series, var: pd.Series, path: Path = FIGURE_PATH) -> None:
    """Save a figure of the daily results, the VaR limit and the days that broke it."""
    result = -losses / 1000  # a loss points down
    limit = -var / 1000
    days = pd.to_datetime(losses.index)
    exceeded = losses > var

    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    axis.bar(days[~exceeded], result[~exceeded], width=1, color="#bdbdbd", label="Daily result")
    axis.bar(
        days[exceeded],
        result[exceeded],
        width=2.5,
        color="#ec4647",
        label=f"Loss above VaR ({exceeded.sum()} of {len(losses)} days)",
    )
    axis.plot(days, limit, color="#257de0", linewidth=2, label="95% VaR limit")

    axis.axhline(0, color="#666666", linewidth=0.8)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.margins(x=0.01, y=0.15)  # room for the legend
    axis.set_ylabel("Result, thousand EUR per day")
    axis.set_title("10 MW in DK1, bought at the Ridge A forecast and sold at spot", loc="left")
    axis.legend(loc="upper left", frameon=False, ncols=3)

    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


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

    losses = daily_losses(data, "ridge_a")
    plot_backtest(losses[TEST_START:], rolling_var(losses, 0.95)[TEST_START:])
    print(f"Saved {FIGURE_PATH.name}")
