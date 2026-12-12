"""Test that no feature uses prices from after the auction or flow-based limits of a later day."""

import pandas as pd

from elpris.build import SQL_DIR
from elpris.database import query, run_script, save
from elpris.models import FLOW_BASED, OPEN_METEO

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
DAY = "2025-10-26"  # 25 hours, because the clocks go back
NEXT_DAY_UTC = "2025-10-26T23:00:00Z"  # midnight in Denmark


def flow_based_limits(start: str, end: str) -> pd.DataFrame:
    """Quarter-hourly limits as JAO publishes them. Each hour alternates 90 and 110."""
    quarters = pd.date_range(start, end, freq="15min", tz="UTC", inclusive="left")
    limits = pd.DataFrame({"dateTimeUtc": quarters.strftime("%Y-%m-%dT%H:%M:%SZ")})
    for column in FLOW_BASED:
        side, area = column.split("_", 1)
        limits[f"{side}_{area.upper()}"] = [90.0, 110.0] * (len(quarters) // 2)
    return limits


def features_for_day(prices: pd.DataFrame, db_path) -> pd.DataFrame:
    """Build the feature table and return the features for DAY, without the price itself."""
    save(prices, "prices", ["hour_utc", "area"], db_path)
    run_script(SQL_DIR / "create_features.sql", db_path)
    day = query(f"SELECT * FROM features WHERE date(hour_dk) = '{DAY}'", db_path)
    return day.drop(columns="price_eur")


def test_features_do_not_depend_on_future_prices(tmp_path):
    db_path = tmp_path / "test.db"
    times = pd.date_range(
        "2025-10-15", "2025-10-30", freq="1h", tz="Europe/Copenhagen", inclusive="left"
    )
    dk1 = pd.DataFrame(
        {
            "hour_utc": times.tz_convert("UTC").strftime(TIME_FORMAT),
            "hour_dk": times.strftime(TIME_FORMAT),
            "area": "DK1",
            "price_eur": [float(i) for i in range(len(times))],
        }
    )
    germany = dk1.assign(area="DE", price_eur=dk1["price_eur"] + 0.5)
    prices = pd.concat([dk1, germany], ignore_index=True)
    forecast = pd.DataFrame(
        {
            "HourUTC": dk1["hour_utc"],
            "PriceArea": "DK1",
            "ForecastType": "Solar",
            "ForecastDayAhead": 100.0,
        }
    )
    save(forecast, "Forecasts_Hour", ["HourUTC", "PriceArea", "ForecastType"], db_path)
    limits = flow_based_limits("2025-10-14T22:00", "2025-10-29T23:00")
    save(limits, "maxNetPos", ["dateTimeUtc"], db_path)
    weather = pd.DataFrame(
        {"hour_utc": dk1["hour_utc"], **{column: 5.0 for column in OPEN_METEO}}
    )
    save(weather, "weather_forecasts", ["hour_utc"], db_path)
    days = pd.date_range("2025-10-10", "2025-10-30").strftime("%Y-%m-%d")
    gas = pd.DataFrame({"day": days, "gas_eur": 30.0})
    save(gas, "gas_prices", ["day"], db_path)
    co2 = pd.DataFrame({"day": ["2025-10-20", "2025-10-23"], "co2_eur": [70.0, 80.0]})
    save(co2, "co2_auctions", ["day"], db_path)
    before = features_for_day(prices, db_path)

    # Change every price from DAY and onwards. The features must stay the same.
    prices.loc[prices["hour_dk"] >= DAY, "price_eur"] = 9999.0
    # Limits for DAY are published before its auction, but the next day's limits are not.
    limits.loc[limits["dateTimeUtc"] >= NEXT_DAY_UTC, "max_DK1"] = 9999.0
    save(limits, "maxNetPos", ["dateTimeUtc"], db_path)
    # Gas and CO2 prices from the day before DAY are not known before the bids on Viking Link
    gas.loc[gas["day"] >= "2025-10-25", "gas_eur"] = 9999.0
    save(gas, "gas_prices", ["day"], db_path)
    save(
        pd.DataFrame({"day": ["2025-10-25"], "co2_eur": [9999.0]}),
        "co2_auctions",
        ["day"],
        db_path,
    )
    after = features_for_day(prices, db_path)

    assert len(before) == 25
    assert before["price_1d"].notna().all()
    assert before["de_1d"].notna().all()
    assert (before["max_dk1"] == 100).all()  # the hourly average of the quarters
    assert (before["wind_horns_rev"] == 5).all()
    assert (before["gas_eur"] == 30).all()
    assert (before["co2_eur"] == 80).all()  # the last auction, three days before DAY
    pd.testing.assert_frame_equal(before, after)
