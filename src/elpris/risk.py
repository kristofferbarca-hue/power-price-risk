"""Value at Risk and Expected Shortfall for 10 MW positions: python -m elpris.risk"""

import numpy as np
import pandas as pd

from elpris.baseline import TEST_END, TEST_START
from elpris.models import CALENDAR, MODELS, PRICES, load_features, walk_forward

MW = 10
WINDOW = 365  # number of past days behind each risk estimate
AREA = "DK1"
RISK_MODELS = [
    "ridge_a",
    "lightgbm_c",
    "lightgbm_cw",
    "lightgbm_gas",
]  # the position is bought at each of these forecasts
# A buyer pays the forecast for every hour and sells at spot, so the buyer loses when the price
# ends below the forecast. A seller has the opposite position and loses when the price ends above it.
SIDES = {"buyer": 1, "seller": -1}
LAMBDA = (
    0.94  # RiskMetrics' decay for daily data, chosen before looking at the test period
)
# Whole weeks before the test start, so the forecasts are cut into the same weeks as in elpris.models.
# The 60 weeks give a full window before the first test day and time for the volatility to settle.
START = str((pd.Timestamp(TEST_START) - pd.Timedelta(weeks=60)).date())


def daily_losses(hours: pd.DataFrame, model: str, side: str = "buyer") -> pd.Series:
    """Loss in EUR per day for 10 MW bought (buyer) or sold (seller) at the forecast and settled at spot.

    A positive number is a loss. Summing the hours also handles days with 23 or 25 hours.
    """
    loss = SIDES[side] * (hours[model] - hours["price_eur"]) * MW
    return loss.groupby(hours["hour_dk"].str[:10]).sum()


def value_at_risk(losses: pd.Series, level: float) -> float:
    """The loss that is not exceeded on a share of the days equal to level."""
    return float(np.quantile(losses, level))


def expected_shortfall(losses: pd.Series, level: float) -> float:
    """The average loss on the days that are at least as bad as the Value at Risk."""
    return float(losses[losses >= value_at_risk(losses, level)].mean())


def ewma_volatility(losses: pd.Series, decay: float = LAMBDA) -> pd.Series:
    """Volatility for each day from the losses of the days before it, with the most weight on the latest."""
    variance = (losses**2).ewm(alpha=1 - decay, adjust=False).mean()
    return np.sqrt(variance.shift(1))


def filtered_risk(
    losses: pd.Series, level: float, window: int = WINDOW, decay: float = LAMBDA
) -> tuple[float, float]:
    """VaR and Expected Shortfall for the day after the last loss.

    The past losses are divided by their volatility on the day, and the quantile of these
    standardised losses is scaled up or down to the volatility of the next day.
    """
    variance = (losses**2).ewm(alpha=1 - decay, adjust=False).mean()
    next_volatility = float(np.sqrt(variance.iloc[-1]))
    standardised = (losses / ewma_volatility(losses, decay)).iloc[-window:]
    return (
        next_volatility * value_at_risk(standardised, level),
        next_volatility * expected_shortfall(standardised, level),
    )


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
    hours = forecast_hours(START, TEST_END)

    rows = []
    for name in RISK_MODELS:
        for side in SIDES:
            losses = daily_losses(hours, name, side)
            last_year = losses.iloc[-WINDOW:]
            row = {
                "model": name,
                "side": side,
                "average result": round(-last_year.mean()),
            }
            for level in [0.95, 0.99]:
                row[f"VaR {level:.0%}"] = round(value_at_risk(last_year, level))
                row[f"ES {level:.0%}"] = round(expected_shortfall(last_year, level))
            for level in [0.95, 0.99]:
                var, shortfall = filtered_risk(losses, level)
                row[f"filtered VaR {level:.0%}"] = round(var)
                row[f"filtered ES {level:.0%}"] = round(shortfall)
            rows.append(row)

    print(
        f"{WINDOW} days from {last_year.index[0]} to {last_year.index[-1]}, EUR per day"
    )
    print("Filtered: scaled to the volatility on the next day, " + TEST_END)
    print(pd.DataFrame(rows).to_string(index=False))
