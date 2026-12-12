"""Figures of the forecasts: python -m elpris.plots (after elpris.models)"""

import matplotlib.pyplot as plt
import pandas as pd

from elpris.backtest import FIGURE_PATH
from elpris.baseline import TEST_END
from elpris.database import query
from elpris.models import FORECASTS_PATH, MODELS

FIGURES = FIGURE_PATH.parent
AREA = "DK1"
TEXT = "#191919"
GRID = "#e5e5e5"

# The same colour for a model in every figure
COLORS = {
    "price_eur": TEXT,
    "yesterday": "#9c9c9c",
    "ridge_a": "#257de0",
    "lightgbm_c": "#f47230",
    "lightgbm_cw": "#6a3d9a",
    "lightgbm_gas": "#d6336c",
    "lightgbm_cb": "#00b894",
}
NAMES = {
    "price_eur": "Actual price",
    "yesterday": "Yesterday's price",
    "ridge_a": "Ridge A",
    "lightgbm_c": "LightGBM C",
    "lightgbm_cw": "LightGBM C + Open-Meteo weather",
    "lightgbm_gas": "LightGBM C + Open-Meteo + gas and CO2",
    "lightgbm_cb": "LightGBM C + Energinet weather (after the auction)",
}
COMPARED = [
    "yesterday",
    "ridge_a",
    "lightgbm_c",
    "lightgbm_cw",
    "lightgbm_gas",
    "lightgbm_cb",
]


def new_figure(title: str, ylabel: str, width: float = 10):
    """Figure with a light horizontal grid and no frame."""
    figure, axis = plt.subplots(figsize=(width, 5), layout="constrained")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.set_title(title, loc="left", color=TEXT)
    axis.set_ylabel(ylabel)
    return figure, axis


def save(figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / name, dpi=150)
    plt.close(figure)
    print(f"Saved {name}")


def plot_error_by(
    hours: pd.DataFrame, group: pd.Series, title: str, xlabel: str, name: str
):
    """Mean absolute error of each model, grouped by group."""
    figure, axis = new_figure(title, "MAE, EUR/MWh")
    for model in COMPARED:
        error = (hours[model] - hours["price_eur"]).abs().groupby(group).mean()
        axis.plot(
            error.index, error, color=COLORS[model], linewidth=2, label=NAMES[model]
        )
    axis.set_xlabel(xlabel)
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False, loc="upper left")
    return figure, axis


def plot_week(hours: pd.DataFrame, first_day: str) -> None:
    """Actual price and two forecasts for one week."""
    days = hours["hour_dk"].str[:10]
    last_day = str((pd.Timestamp(first_day) + pd.Timedelta(days=7)).date())
    week = hours[(days >= first_day) & (days < last_day)].sort_values("hour_utc")
    times = pd.to_datetime(week["hour_utc"])

    figure, axis = new_figure(
        f"Price and forecasts in {AREA}, week from {first_day}", "EUR/MWh"
    )
    for model in ["price_eur", "lightgbm_c", "lightgbm_cw", "lightgbm_gas"]:
        width = 2.5 if model == "price_eur" else 1.5
        axis.plot(
            times, week[model], color=COLORS[model], linewidth=width, label=NAMES[model]
        )
    axis.legend(frameon=False, loc="upper right")
    save(figure, "forecast_week.png")


def plot_importance(model_name: str, path: str) -> None:
    """The 15 features a LightGBM model gains most from, trained on all days before the test end."""
    make_model, columns, _ = MODELS[model_name]
    data = query(
        f"SELECT * FROM features WHERE area = '{AREA}' AND hour_dk < '{TEST_END}'"
    )
    data = data.dropna(subset=["price_eur", "price_7d"])
    model = make_model()
    trees = getattr(model, "model", model)  # the gas model wraps its LightGBM
    trees.set_params(importance_type="gain")
    model.fit(data[columns], data["price_eur"])
    gain = pd.Series(trees.feature_importances_, columns)
    top = (gain / gain.sum()).nlargest(15).sort_values()

    figure, axis = new_figure(f"What {NAMES[model_name]} uses in {AREA}", "", width=8)
    axis.barh(top.index, top * 100, color=COLORS[model_name], height=0.7)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_xlabel("Share of the total gain, %")
    save(figure, path)


if __name__ == "__main__":
    forecasts = pd.read_csv(FORECASTS_PATH)
    hours = forecasts[forecasts["area"] == AREA]

    month = hours["hour_dk"].str[:7]
    figure, axis = plot_error_by(hours, month, f"Error by month in {AREA}", "", "")
    axis.tick_params(axis="x", rotation=45)
    save(figure, "error_by_month.png")

    hour = hours["hour_dk"].str[11:13].astype(int)
    figure, axis = plot_error_by(
        hours, hour, f"Error by hour of the day in {AREA}", "Hour", ""
    )
    axis.set_xticks(range(0, 24, 3))
    save(figure, "error_by_hour.png")

    plot_week(hours, "2026-11-09")
    plot_importance("lightgbm_cw", "feature_importance.png")
    plot_importance("lightgbm_gas", "feature_importance_gas.png")
