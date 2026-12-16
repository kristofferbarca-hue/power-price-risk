"""Test the live check of the Open-Meteo forecasts without calling the API."""

import pandas as pd
import pytest

from elpris.live import compare_day, delivery_hours
from elpris.weather import weather_columns


@pytest.mark.parametrize(
    ("day", "hours"), [("2026-12-13", 24), ("2027-03-28", 23), ("2026-10-25", 25)]
)
def test_a_danish_day_has_23_24_or_25_hours(day, hours):
    assert len(delivery_hours(day)) == hours


def test_first_hour_of_a_winter_day_starts_the_evening_before_in_utc():
    assert str(delivery_hours("2026-12-13")[0]) == "2026-12-12 23:00:00+00:00"


def test_compare_counts_missing_and_changed_values():
    index = pd.Index(["2026-12-12T23:00:00", "2026-12-13T00:00:00"], name="hour_utc")
    columns = weather_columns()
    archive = pd.DataFrame(5.0, index=index, columns=columns)
    saved = archive.copy()
    saved.iloc[0, 0] = None  # not published at the time of the snapshot
    saved.iloc[1, 1] = 7.0  # changed in the archive afterwards
    saved.insert(0, "fetched_dk", "2026-12-12T09:30")

    result = compare_day(saved, archive)

    assert result["before_auction"]
    assert result["missing_live"] == 1
    assert result["missing_archive"] == 0
    assert result["largest_difference"] == 2.0
    assert result["share_equal"] == pytest.approx(1 - 1 / (2 * len(columns) - 1))


def small_database(db_path, last_day: str) -> None:
    """Hourly DK1 and DE prices up to last_day, with every other table the features need."""
    from test_features import TIME_FORMAT, flow_based_limits

    from elpris.database import save
    from elpris.models import OPEN_METEO

    times = pd.date_range(
        "2025-10-15", last_day, freq="1h", tz="Europe/Copenhagen", inclusive="left"
    )
    dk1 = pd.DataFrame(
        {
            "hour_utc": times.tz_convert("UTC").strftime(TIME_FORMAT),
            "hour_dk": times.strftime(TIME_FORMAT),
            "area": "DK1",
            "price_eur": [float(i) for i in range(len(times))],
        }
    )
    prices = pd.concat([dk1, dk1.assign(area="DE")], ignore_index=True)
    save(prices, "prices", ["hour_utc", "area"], db_path)
    forecast = pd.DataFrame(
        {
            "HourUTC": dk1["hour_utc"],
            "PriceArea": "DK1",
            "ForecastType": "Solar",
            "ForecastDayAhead": 1.0,
        }
    )
    save(forecast, "Forecasts_Hour", ["HourUTC", "PriceArea", "ForecastType"], db_path)
    save(
        flow_based_limits("2025-10-14T22:00", "2025-11-02T23:00"),
        "maxNetPos",
        ["dateTimeUtc"],
        db_path,
    )
    weather = pd.DataFrame(
        {"hour_utc": dk1["hour_utc"], **dict.fromkeys(OPEN_METEO, 5.0)}
    )
    save(weather, "weather_forecasts", ["hour_utc"], db_path)
    days = pd.date_range("2025-10-10", "2025-11-02").strftime("%Y-%m-%d")
    save(pd.DataFrame({"day": days, "gas_eur": 30.0}), "gas_prices", ["day"], db_path)
    save(pd.DataFrame({"day": days, "co2_eur": 70.0}), "co2_auctions", ["day"], db_path)


def test_features_of_a_day_without_prices_use_only_earlier_days(tmp_path):
    from elpris.database import query
    from elpris.live import features_with_day

    db_path = tmp_path / "test.db"
    small_database(db_path, "2025-10-29")  # prices up to 28 October

    features = features_with_day("2025-10-29", db_path)
    day = features[
        (features["hour_dk"].str[:10] == "2025-10-29") & (features["area"] == "DK1")
    ]
    last = query(
        "SELECT * FROM prices WHERE hour_dk LIKE '2025-10-28%' AND area = 'DK1'",
        db_path,
    )

    assert len(day) == 24
    assert day["price_eur"].isna().all()
    assert day["price_1d"].tolist() == last["price_eur"].tolist()
    assert (day["gas_eur"] == 30).all()
    # The stored database gets no features table and no rows for the day
    stored = query("SELECT name FROM sqlite_master", db_path)["name"].tolist()
    assert "features" not in stored and "delivery" not in stored
    assert (
        query(
            "SELECT COUNT(*) AS n FROM prices WHERE hour_dk >= '2025-10-29'", db_path
        )["n"][0]
        == 0
    )


def test_score_compares_saved_forecasts_with_the_prices(tmp_path):
    from elpris.database import save
    from elpris.live import LIVE_MODELS, score

    db_path = tmp_path / "test.db"
    prices = pd.DataFrame(
        {
            "hour_utc": ["2026-12-12T23:00:00", "2026-12-13T00:00:00"],
            "area": "DK1",
            "price_eur": [100.0, 120.0],
        }
    )
    save(prices, "prices", ["hour_utc", "area"], db_path)
    folder = tmp_path / "forecasts"
    folder.mkdir()
    saved = prices.drop(columns="price_eur").assign(made_dk="2026-12-12T09:44")
    for name in LIVE_MODELS:
        saved[name] = [110.0, 110.0]
    saved.to_csv(folder / "2026-12-13.csv", index=False)
    # A day whose prices are not known yet is left out
    saved.assign(hour_utc=["2026-12-13T23:00:00", "2026-12-14T00:00:00"]).to_csv(
        folder / "2026-12-14.csv", index=False
    )

    # Quarter forecasts of the first hour, scored against the quarter-hour prices
    quarter_prices = pd.DataFrame(
        {
            "TimeUTC": ["2026-12-12T23:00:00", "2026-12-12T23:15:00"],
            "PriceArea": "DK1",
            "DayAheadPriceEUR": [90.0, 110.0],
        }
    )
    save(quarter_prices, "DayAheadPrices", ["TimeUTC", "PriceArea"], db_path)
    quarters = pd.DataFrame(
        {
            "made_dk": "2026-12-12T09:45",
            "time_utc": ["2026-12-12T23:00:00", "2026-12-12T23:15:00"],
            "area": "DK1",
        }
    )
    for name in LIVE_MODELS:
        quarters[name] = [95.0, 100.0]
    (tmp_path / "quarters").mkdir()
    quarters.to_csv(tmp_path / "quarters" / "2026-12-13.csv", index=False)

    table = score(folder, db_path)

    assert table["lightgbm_gas_quarters"].tolist() == [7.5]
    assert table["day"].tolist() == ["2026-12-13"]
    assert table["lightgbm_gas"].tolist() == [10.0]
    assert table["before_bids"].tolist() == [True]
