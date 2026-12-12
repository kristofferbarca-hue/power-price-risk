-- One row per hour and area with the price and everything the models may use.
-- Prices are only joined from earlier days, which were known before the auction at 12:00.
-- Wind and solar forecasts are published at 18:00, after the auction. Only model B uses them.
-- Neighbouring areas are included because congestion on the borders also moves Danish prices.
DROP TABLE IF EXISTS features;

CREATE TABLE features AS
WITH hourly AS (
    SELECT
        area,
        date(hour_dk) AS day,
        strftime('%H', hour_dk) AS hour,
        AVG(price_eur) AS price
    FROM prices
    GROUP BY 1, 2, 3
),
neighbours AS (
    SELECT
        day,
        hour,
        MAX(CASE WHEN area = 'DK1' THEN price END) AS dk1,
        MAX(CASE WHEN area = 'DK2' THEN price END) AS dk2,
        MAX(CASE WHEN area = 'DE' THEN price END) AS de,
        MAX(CASE WHEN area = 'NO2' THEN price END) AS no2,
        MAX(CASE WHEN area = 'SE3' THEN price END) AS se3,
        MAX(CASE WHEN area = 'SE4' THEN price END) AS se4
    FROM hourly
    GROUP BY day, hour
),
daily AS (
    SELECT area, day, AVG(price) AS mean, MIN(price) AS low, MAX(price) AS high
    FROM hourly
    GROUP BY area, day
),
forecasts AS (
    SELECT
        HourUTC AS hour_utc,
        PriceArea AS area,
        MAX(CASE WHEN ForecastType = 'Offshore Wind' THEN ForecastDayAhead END) AS offshore,
        MAX(CASE WHEN ForecastType = 'Onshore Wind' THEN ForecastDayAhead END) AS onshore,
        MAX(CASE WHEN ForecastType = 'Solar' THEN ForecastDayAhead END) AS solar
    FROM Forecasts_Hour
    GROUP BY 1, 2
)
SELECT
    p.hour_utc,
    p.hour_dk,
    p.area,
    p.price_eur,
    CAST(strftime('%H', p.hour_dk) AS INTEGER) AS hour,
    CAST(strftime('%w', p.hour_dk) AS INTEGER) AS weekday,
    CAST(strftime('%m', p.hour_dk) AS INTEGER) AS month,
    d1.price AS price_1d,
    d2.price AS price_2d,
    d7.price AS price_7d,
    y.mean AS mean_1d,
    y.low AS low_1d,
    y.high AS high_1d,
    n.dk1 AS dk1_1d,
    n.dk2 AS dk2_1d,
    n.de AS de_1d,
    n.no2 AS no2_1d,
    n.se3 AS se3_1d,
    n.se4 AS se4_1d,
    f.offshore,
    f.onshore,
    f.solar
FROM prices AS p
LEFT JOIN hourly AS d1
    ON d1.area = p.area
    AND d1.day = date(p.hour_dk, '-1 day')
    AND d1.hour = strftime('%H', p.hour_dk)
LEFT JOIN hourly AS d2
    ON d2.area = p.area
    AND d2.day = date(p.hour_dk, '-2 days')
    AND d2.hour = strftime('%H', p.hour_dk)
LEFT JOIN hourly AS d7
    ON d7.area = p.area
    AND d7.day = date(p.hour_dk, '-7 days')
    AND d7.hour = strftime('%H', p.hour_dk)
LEFT JOIN daily AS y
    ON y.area = p.area AND y.day = date(p.hour_dk, '-1 day')
LEFT JOIN neighbours AS n
    ON n.day = date(p.hour_dk, '-1 day') AND n.hour = strftime('%H', p.hour_dk)
LEFT JOIN forecasts AS f
    ON f.area = p.area AND f.hour_utc = p.hour_utc
WHERE p.area IN ('DK1', 'DK2');