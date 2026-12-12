"""Test that no price feature, in Denmark or a neighbouring area, uses data from after the auction."""

import pandas as pd

from elpris.build import SQL_DIR
from elpris.database import query, run_script, save

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
DAY = "2025-10-26"  # 25 hours, because the clocks go back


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
    before = features_for_day(prices, db_path)

    # Change every price from DAY and onwards. The features must stay the same.
    prices.loc[prices["hour_dk"] >= DAY, "price_eur"] = 9999.0
    after = features_for_day(prices, db_path)

    assert len(before) == 25
    assert before["price_1d"].notna().all()
    assert before["de_1d"].notna().all()
    pd.testing.assert_frame_equal(before, after)