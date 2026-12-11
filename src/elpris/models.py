"""Walk-forward test of the models against the baseline: python -m elpris.models"""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from elpris.baseline import TEST_END, TEST_START, mae_by_level
from elpris.database import query

CALENDAR = ["weekday", "month"]
PRICES = ["price_1d", "price_2d", "price_7d", "mean_1d", "low_1d", "high_1d"]
WEATHER = ["offshore", "onshore", "solar"]  # published after the auction, model B only

MODELS = {"ridge_a": PRICES, "ridge_b": PRICES + WEATHER}


def make_ridge(numbers: list[str]):
    """Linear model with scaled numbers and one column per weekday and month."""
    columns = make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(handle_unknown="ignore"), CALENDAR),
    )
    return make_pipeline(columns, Ridge(alpha=1))


def walk_forward(data: pd.DataFrame, numbers: list[str], start: str, end: str) -> pd.Series:
    """Forecast each week with models trained only on the days before that week.

    There is one model per area and hour, since prices behave differently over the day.
    """
    day = data["hour_dk"].str[:10]
    forecasts = []

    for week in pd.date_range(start, end, freq="7D", inclusive="left"):
        first = str(week.date())
        last = min(str((week + pd.Timedelta(days=7)).date()), end)
        train = data[day < first]
        test = data[(day >= first) & (day < last)]

        for key, rows in test.groupby(["area", "hour"]):
            past = train[(train["area"] == key[0]) & (train["hour"] == key[1])]
            model = make_ridge(numbers).fit(past[numbers + CALENDAR], past["price_eur"])
            forecasts.append(pd.Series(model.predict(rows[numbers + CALENDAR]), rows.index))

    return pd.concat(forecasts)


if __name__ == "__main__":
    data = query("SELECT * FROM features").dropna()  # the same hours for every model
    test = data[(data["hour_dk"] >= TEST_START) & (data["hour_dk"] < TEST_END)]

    results = test[["hour_dk", "area", "price_eur"]].copy()
    results["yesterday"] = test["price_1d"]
    for name, numbers in MODELS.items():
        results[name] = walk_forward(data, numbers, TEST_START, TEST_END)

    print(f"{len(results)} hours from {TEST_START} to {TEST_END}")
    for name in ["yesterday", *MODELS]:
        print(f"\nMAE for {name}, EUR/MWh")
        print(mae_by_level(results, name).round(1).to_string())