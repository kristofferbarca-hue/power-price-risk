"""Walk-forward test of the models against the baseline: python -m elpris.models"""

import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from elpris.baseline import TEST_END, TEST_START, mae_by_level
from elpris.database import DB_PATH, query
from elpris.holidays import HOLIDAYS, add_holidays
from elpris.weather import weather_columns

CALENDAR = ["weekday", "month"]
PRICES = ["price_1d", "price_2d", "price_7d", "mean_1d", "low_1d", "high_1d"]
WEATHER = [
    "offshore",
    "onshore",
    "solar",
]  # published after the auction, models B and CB only
NEIGHBOURS = [
    "dk1_1d",
    "dk2_1d",
    "de_1d",
    "no2_1d",
    "se3_1d",
    "se4_1d",
]  # yesterday, same hour
FLOW_BASED = [
    f"{side}_{area}"
    for area in [
        "dk1",
        "dk2",
        "dk1_co",
        "dk1_de",
        "dk1_ks",
        "dk1_sb",
        "dk1_sk",
        "dk2_ko",
        "dk2_sb",
        "no2",
        "se3",
        "se4",
    ]
    for side in ["min", "max"]
]  # from JAO, published before the auction; missing before 30 October 2024
OPEN_METEO = (
    weather_columns()
)  # made 48 hours ahead, before the auction; missing before 8 March 2024


def make_ridge():
    """Linear model with one column per weekday and month, and all other columns scaled."""
    columns = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CALENDAR),
        remainder=StandardScaler(),
    )
    return make_pipeline(columns, Ridge(alpha=1))


def make_lightgbm():
    """Decision trees that minimise the absolute error, the same measure we report."""
    return LGBMRegressor(
        objective="mae",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        random_state=1,
        n_jobs=1,
        verbose=-1,
    )


# Ridge needs one model per hour. LightGBM learns the differences from the hour column.
RIDGE_GROUPS = ["area", "hour"]
TREE_GROUPS = ["area"]
MODELS = {
    "ridge_a": (make_ridge, CALENDAR + PRICES, RIDGE_GROUPS),
    "ridge_b": (make_ridge, CALENDAR + PRICES + WEATHER, RIDGE_GROUPS),
    "lightgbm_a": (make_lightgbm, ["hour"] + CALENDAR + PRICES, TREE_GROUPS),
    "lightgbm_b": (make_lightgbm, ["hour"] + CALENDAR + PRICES + WEATHER, TREE_GROUPS),
    # Holidays help Ridge, while LightGBM finds them from yesterday's low prices
    "ridge_n": (make_ridge, CALENDAR + PRICES + NEIGHBOURS + HOLIDAYS, RIDGE_GROUPS),
    "lightgbm_n": (
        make_lightgbm,
        ["hour"] + CALENDAR + PRICES + NEIGHBOURS,
        TREE_GROUPS,
    ),
    # LightGBM handles the missing flow-based values, so it can still learn from 2023 and 2024
    "lightgbm_c": (
        make_lightgbm,
        ["hour"] + CALENDAR + PRICES + NEIGHBOURS + FLOW_BASED,
        TREE_GROUPS,
    ),
    # Model C plus weather forecasts from before the auction: the best model that could be traded on
    "lightgbm_cw": (
        make_lightgbm,
        ["hour"] + CALENDAR + PRICES + NEIGHBOURS + FLOW_BASED + OPEN_METEO,
        TREE_GROUPS,
    ),
    # Model C plus Energinet's forecasts from after the auction: shows what better weather data is worth
    "lightgbm_cb": (
        make_lightgbm,
        ["hour"] + CALENDAR + PRICES + NEIGHBOURS + FLOW_BASED + WEATHER,
        TREE_GROUPS,
    ),
}
FORECASTS_PATH = DB_PATH.parent / "forecasts.csv"  # used by the figures
# The same hours for every model. Flow-based and Open-Meteo values may be missing in the early years.
REQUIRED = CALENDAR + PRICES + WEATHER + NEIGHBOURS


def load_features(
    area: str | None = None, required: list[str] = REQUIRED
) -> pd.DataFrame:
    """The feature table with holidays, for one area or both, without hours missing a required column."""
    where = f" WHERE area = '{area}'" if area else ""
    data = query(f"SELECT * FROM features{where}").dropna(subset=required)
    return add_holidays(data.reset_index(drop=True))


def fit_and_predict(
    make_model, columns: list[str], past: pd.DataFrame, rows: pd.DataFrame
) -> pd.Series:
    """Train one model on the past and forecast the rows."""
    model = make_model().fit(past[columns], past["price_eur"])
    return pd.Series(model.predict(rows[columns]), rows.index)


def walk_forward(
    data: pd.DataFrame,
    make_model,
    columns: list[str],
    groups: list[str],
    start: str,
    end: str,
    n_jobs: int = -1,
) -> pd.Series:
    """Forecast each week with models trained only on the days before that week.

    One model is trained for each combination of the group columns. The models do not depend on
    each other, so they are trained in parallel on n_jobs cores (-1 means all). Each model uses one
    core and a fixed seed, so the forecasts are the same whatever n_jobs is.
    """
    day = data["hour_dk"].str[:10]
    data = data[[*dict.fromkeys(groups + columns), "price_eur"]]

    def tasks():
        # A generator, so only the tasks waiting for a free core are kept in memory
        for week in pd.date_range(start, end, freq="7D", inclusive="left"):
            first = str(week.date())
            last = min(str((week + pd.Timedelta(days=7)).date()), end)
            train = data[day < first].groupby(groups)
            test = data[(day >= first) & (day < last)].groupby(groups)
            for key, rows in test:
                yield delayed(fit_and_predict)(
                    make_model, columns, train.get_group(key), rows
                )

    forecasts = Parallel(n_jobs=n_jobs)(tasks())
    return pd.concat(forecasts)


if __name__ == "__main__":
    data = load_features()
    test = data[(data["hour_dk"] >= TEST_START) & (data["hour_dk"] < TEST_END)]

    results = test[["hour_utc", "hour_dk", "area", "price_eur"]].copy()
    results["yesterday"] = test["price_1d"]
    for name, (make_model, columns, groups) in MODELS.items():
        print(f"Training {name}")
        results[name] = walk_forward(
            data, make_model, columns, groups, TEST_START, TEST_END
        )

    names = ["yesterday", *MODELS]
    print(f"\n{len(results)} hours from {TEST_START} to {TEST_END}")
    for area in ["DK1", "DK2"]:
        table = pd.DataFrame(
            {name: mae_by_level(results, name)[area] for name in names}
        )
        print(f"\nMAE in {area}, EUR/MWh")
        print(table.round(1).to_string())

    results.to_csv(FORECASTS_PATH, index=False)
    print(f"\nSaved the forecasts in {FORECASTS_PATH.name}")
