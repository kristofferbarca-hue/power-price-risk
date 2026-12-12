"""Value at Risk and Expected Shortfall for a 10 MW position: python -m elpris.risk"""

import numpy as np
import pandas as pd

from elpris.baseline import TEST_END
from elpris.models import CALENDAR, MODELS, PRICES, load_features, walk_forward

MW = 10
WINDOW = 365  # number of past days behind each risk estimate
AREA = "DK1"
RISK_MODELS = [
    "ridge_a",
    "lightgbm_c",
    "lightgbm_cw",
]  # the position is bought at each of these forecasts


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


def forecast_hours(
    start: str, end: str, models: list[str] = RISK_MODELS
) -> pd.DataFrame:
    """The hours in AREA from start to end with a walk-forward forecast from each model.

    Only days without the calendar or prices are left out, so no day is lost to a column
    the risk models do not use. LightGBM handles the other missing values.
    """
    data = load_features(AREA, required=CALENDAR + PRICES)
    for name in models:
        make_model, columns, groups = MODELS[name]
        data[name] = walk_forward(data, make_model, columns, groups, start, end)
    return data.dropna(subset=models)


if __name__ == "__main__":
    start = str((pd.Timestamp(TEST_END) - pd.Timedelta(days=WINDOW)).date())
    hours = forecast_hours(start, TEST_END)

    rows = []
    for name in RISK_MODELS:
        losses = daily_losses(hours, name)
        row = {"model": name, "average result": round(-losses.mean())}
        for level in [0.95, 0.99]:
            row[f"VaR {level:.0%}"] = round(value_at_risk(losses, level))
            row[f"ES {level:.0%}"] = round(expected_shortfall(losses, level))
        rows.append(row)

    print(
        f"{len(losses)} days from {losses.index[0]} to {losses.index[-1]}, EUR per day"
    )
    print(pd.DataFrame(rows).to_string(index=False))
