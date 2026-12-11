-- Gaps in the hourly series. No rows means no missing hours.
WITH steps AS (
    SELECT
        area,
        hour_utc,
        LAG(hour_utc) OVER (PARTITION BY area ORDER BY hour_utc) AS previous_hour
    FROM prices
    WHERE area IN ('DK1', 'DK2')
)
SELECT
    area,
    previous_hour AS last_hour_before_gap,
    hour_utc AS first_hour_after_gap,
    CAST(ROUND((julianday(hour_utc) - julianday(previous_hour)) * 24) AS INTEGER) - 1 AS missing
FROM steps
WHERE missing > 0
ORDER BY area, hour_utc;
