"""Baseline forecasts: the price in the same hour last week and yesterday."""

from pathlib import Path

import pandas as pd

from elpris.database import DB_PATH, query

TEST_START = "2025-10-01"  # first day with quarter-hourly prices
TEST_END = "2026-12-01"  # not included; fixed so results can be reproduced

LEVELS = [-float("inf"), 0, 50, 100, 200, float("inf")]
LEVEL_NAMES = ["below 0", "0-50", "50-100", "100-200", "above 200"]


def load_baselines(
    start: str = TEST_START, end: str = TEST_END, db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Return actual prices and both baseline forecasts for DK1 and DK2."""
    sql = f"""
        WITH lagged AS (
            SELECT
                hour_dk,
                area,
                price_eur,
                LAG(price_eur, 7 * 24) OVER by_area AS last_week,
                -- The 25th hour in October would otherwise use a price from the same day
                CASE
                    WHEN date(LAG(hour_dk, 24) OVER by_area) = date(hour_dk)
                    THEN LAG(price_eur, 25) OVER by_area
                    ELSE LAG(price_eur, 24) OVER by_area
                END AS yesterday
            FROM prices
            WHERE area IN ('DK1', 'DK2')
            WINDOW by_area AS (PARTITION BY area ORDER BY hour_utc)
        )
        SELECT * FROM lagged
        WHERE hour_dk >= '{start}' AND hour_dk < '{end}'
    """
    return query(sql, db_path)


def mae_by_level(forecasts: pd.DataFrame, model: str) -> pd.DataFrame:
    """Mean absolute error in EUR/MWh by actual price level and in total."""
    area = forecasts["area"]
    error = (forecasts["price_eur"] - forecasts[model]).abs()
    level = pd.cut(forecasts["price_eur"], LEVELS, right=False, labels=LEVEL_NAMES)

    table = (
        error.groupby([level.astype(str), area]).mean().unstack().reindex(LEVEL_NAMES)
    )
    table.loc["total"] = error.groupby(area).mean()
    return table


if __name__ == "__main__":
    forecasts = load_baselines()
    for model in ["last_week", "yesterday"]:
        print(f"\nMAE for {model}, EUR/MWh")
        print(mae_by_level(forecasts, model).round(1).to_string())
