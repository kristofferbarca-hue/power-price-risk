"""Backtest the Value at Risk with a Kupiec test: python -m elpris.backtest"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binom, chi2

from elpris.baseline import TEST_END, TEST_START
from elpris.database import DB_PATH
from elpris.risk import (
    AREA,
    RISK_MODELS,
    SIDES,
    START,
    WINDOW,
    daily_losses,
    ewma_volatility,
    forecast_hours,
)

FIGURE_PATH = Path(__file__).parents[2] / "figures" / "var_backtest.png"
FIGURE_MODELS = ["lightgbm_cw", "lightgbm_gas"]  # one panel each, on the same scale
VAR_PATH = DB_PATH.parent / "var_backtest.csv"  # used by elpris.dashboard
NAMES = {
    "ridge_a": "Ridge A",
    "lightgbm_c": "LightGBM C",
    "lightgbm_cw": "LightGBM C + Open-Meteo",
    "lightgbm_gas": "LightGBM C + Open-Meteo + gas and CO2",
}


def rolling_var(losses: pd.Series, level: float, window: int = WINDOW) -> pd.Series:
    """Value at Risk for each day, based only on the losses of the days before it."""
    return losses.rolling(window).quantile(level).shift(1)


def filtered_var(losses: pd.Series, level: float, window: int = WINDOW) -> pd.Series:
    """VaR for each day that follows the recent volatility.

    The losses are divided by the volatility known before each day. The rolling quantile of these
    standardised losses is then scaled back with the volatility of the day itself.
    """
    volatility = ewma_volatility(losses)
    return rolling_var(losses / volatility, level, window) * volatility


def var_by_day(hours: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """The loss and every VaR of each day in the test period, one row per day, model and side."""
    frames = []
    for model in models:
        for side in SIDES:
            losses = daily_losses(hours, model, side)
            frame = pd.DataFrame({"loss": losses})
            for method, var_of in [("plain", rolling_var), ("filtered", filtered_var)]:
                for level in [0.95, 0.99]:
                    frame[f"{method}_{level:.0%}"] = var_of(losses, level)
            frames.append(
                frame[TEST_START:]
                .rename_axis("day")
                .reset_index()
                .assign(model=model, side=side)
            )
    return pd.concat(frames, ignore_index=True)[
        [
            "day",
            "model",
            "side",
            "loss",
            "plain_95%",
            "plain_99%",
            "filtered_95%",
            "filtered_99%",
        ]
    ]


def kupiec_p_value(exceedances: int, days: int, level: float) -> float:
    """Probability of a deviation at least this large if the VaR level is correct.

    Below 0.05 we reject that the share of exceedances is 1 - level.
    """
    expected = binom.logpmf(exceedances, days, 1 - level)
    observed = binom.logpmf(exceedances, days, exceedances / days)
    return float(chi2.sf(2 * (observed - expected), df=1))


def plot_backtest(
    panels: dict[str, tuple[pd.Series, pd.Series, pd.Series]], path: Path = FIGURE_PATH
) -> None:
    """Save a figure with one panel per model of the daily errors, the VaR and the days that broke it.

    panels maps a model to its buyer losses, buyer VaR and seller VaR.
    Up means the price ended above the forecast, which is a loss for the seller.
    Down means it ended below, which is a loss for the buyer.
    """
    figure, axes = plt.subplots(
        len(panels),
        1,
        figsize=(10, 4.2 * len(panels)),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for axis, (model, series) in zip(axes, panels.items()):
        plot_backtest_panel(axis, model, *series)
    axes[-1].set_ylabel("")
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_backtest_panel(
    axis,
    model: str,
    buyer_losses: pd.Series,
    buyer_var: pd.Series,
    seller_var: pd.Series,
) -> None:
    """One panel of the backtest figure."""
    error = -buyer_losses / 1000
    days = pd.to_datetime(buyer_losses.index)
    buyer_broken = buyer_losses > buyer_var
    seller_broken = -buyer_losses > seller_var
    broken = buyer_broken | seller_broken

    axis.bar(
        days[~broken],
        error[~broken],
        width=1,
        color="#bdbdbd",
        label="Spot minus forecast",
    )
    axis.bar(
        days[broken],
        error[broken],
        width=2.5,
        color="#ec4647",
        label=f"Beyond VaR ({seller_broken.sum()} up, {buyer_broken.sum()} down, of {len(days)} days)",
    )
    axis.plot(
        days,
        seller_var / 1000,
        color="#257de0",
        linewidth=2,
        label="95% VaR, seller (up) and buyer (down)",
    )
    axis.plot(days, -buyer_var / 1000, color="#257de0", linewidth=2)

    axis.axhline(0, color="#666666", linewidth=0.8)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.margins(x=0.01, y=0.05)
    axis.set_ylabel("Thousand EUR per day for 10 MW")
    title = f"Daily error of the {NAMES[model]} forecast in {AREA}, in EUR for 10 MW"
    axis.set_title(title, loc="left")
    axis.legend(loc="upper left", frameon=False, ncols=3, fontsize=9)


if __name__ == "__main__":
    hours = forecast_hours(START, TEST_END)
    hours["yesterday"] = hours[
        "price_1d"
    ]  # historical simulation: past daily price changes

    rows = []
    for model in [*RISK_MODELS, "yesterday"]:
        for side in SIDES:
            losses = daily_losses(hours, model, side)
            for method, var_of in [("plain", rolling_var), ("filtered", filtered_var)]:
                for level in [0.95, 0.99]:
                    var = var_of(losses, level)[TEST_START:]
                    exceeded = losses[TEST_START:] > var
                    rows.append(
                        {
                            "model": model,
                            "side": side,
                            "method": method,
                            "level": level,
                            "average_var": round(var.mean()),
                            "days": len(var),
                            "expected": round(len(var) * (1 - level), 1),
                            "exceeded": exceeded.sum(),
                            "p_value": round(
                                kupiec_p_value(exceeded.sum(), len(var), level), 3
                            ),
                        }
                    )
    print(pd.DataFrame(rows).to_string(index=False))
    var_by_day(hours, [*RISK_MODELS, "yesterday"]).round(1).to_csv(
        VAR_PATH, index=False
    )
    print(f"Saved {VAR_PATH.name}")

    panels = {}
    for model in FIGURE_MODELS:
        buyer = daily_losses(hours, model, "buyer")
        seller = daily_losses(hours, model, "seller")
        panels[model] = (
            buyer[TEST_START:],
            filtered_var(buyer, 0.95)[TEST_START:],
            filtered_var(seller, 0.95)[TEST_START:],
        )
    plot_backtest(panels)
    print(f"Saved {FIGURE_PATH.name}")
