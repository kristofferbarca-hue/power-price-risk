-- One row per hour and area with the price and everything the models may use.
-- Prices are only joined from earlier days, which were known before the auction at 12:00.
-- Wind and solar forecasts are published at 18:00, after the auction. Only model B uses them.
-- Neighbouring areas are included because congestion on the borders also moves Danish prices.
-- Flow-based limits for the delivery day are published by JAO around 09:30, before the auction.
-- They exist from 30 October 2024 and are NULL before.
-- Gas and CO2 prices are taken from the gas day and auctions that ended two days before the delivery day.
-- Open-Meteo's weather forecasts were made 48 hours ahead, before the auction. They are NULL before 8 March 2024.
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
flow_based AS (
    -- The largest import (min) and export (max) of each area and HVDC link, averaged to hours
    SELECT
        substr(dateTimeUtc, 1, 13) || ':00:00' AS hour_utc,
        AVG(min_DK1) AS min_dk1,
        AVG(max_DK1) AS max_dk1,
        AVG(min_DK2) AS min_dk2,
        AVG(max_DK2) AS max_dk2,
        AVG(min_DK1_CO) AS min_dk1_co,
        AVG(max_DK1_CO) AS max_dk1_co,
        AVG(min_DK1_DE) AS min_dk1_de,
        AVG(max_DK1_DE) AS max_dk1_de,
        AVG(min_DK1_KS) AS min_dk1_ks,
        AVG(max_DK1_KS) AS max_dk1_ks,
        AVG(min_DK1_SB) AS min_dk1_sb,
        AVG(max_DK1_SB) AS max_dk1_sb,
        AVG(min_DK1_SK) AS min_dk1_sk,
        AVG(max_DK1_SK) AS max_dk1_sk,
        AVG(min_DK2_KO) AS min_dk2_ko,
        AVG(max_DK2_KO) AS max_dk2_ko,
        AVG(min_DK2_SB) AS min_dk2_sb,
        AVG(max_DK2_SB) AS max_dk2_sb,
        AVG(min_NO2) AS min_no2,
        AVG(max_NO2) AS max_no2,
        AVG(min_SE3) AS min_se3,
        AVG(max_SE3) AS max_se3,
        AVG(min_SE4) AS min_se4,
        AVG(max_SE4) AS max_se4
    FROM maxNetPos
    GROUP BY 1
),
fuels AS (
    -- The latest gas and CO2 prices known two days before each delivery day.
    -- A gas plant with 55% efficiency burns 1/0.55 MWh gas and emits 0.37 t CO2 per MWh power.
    SELECT
        day,
        gas_eur,
        co2_eur,
        gas_eur / 0.55 + 0.37 * co2_eur AS gas_plant_cost
    FROM (
        SELECT
            days.day,
            (SELECT gas_eur FROM gas_prices AS g WHERE g.day <= date(days.day, '-2 days')
             ORDER BY g.day DESC LIMIT 1) AS gas_eur,
            (SELECT co2_eur FROM co2_auctions AS c WHERE c.day <= date(days.day, '-2 days')
             ORDER BY c.day DESC LIMIT 1) AS co2_eur
        FROM (SELECT DISTINCT date(hour_dk) AS day FROM prices) AS days
    )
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
    fb.min_dk1,
    fb.max_dk1,
    fb.min_dk2,
    fb.max_dk2,
    fb.min_dk1_co,
    fb.max_dk1_co,
    fb.min_dk1_de,
    fb.max_dk1_de,
    fb.min_dk1_ks,
    fb.max_dk1_ks,
    fb.min_dk1_sb,
    fb.max_dk1_sb,
    fb.min_dk1_sk,
    fb.max_dk1_sk,
    fb.min_dk2_ko,
    fb.max_dk2_ko,
    fb.min_dk2_sb,
    fb.max_dk2_sb,
    fb.min_no2,
    fb.max_no2,
    fb.min_se3,
    fb.max_se3,
    fb.min_se4,
    fb.max_se4,
    f.offshore,
    f.onshore,
    f.solar,
    w.wind_horns_rev,
    w.wind_anholt,
    w.wind_kriegers_flak,
    w.wind_west_jutland,
    w.wind_north_jutland,
    w.wind_lolland,
    w.wind_schleswig,
    w.wind_german_bight,
    w.wind_lower_saxony,
    w.wind_brandenburg,
    w.wind_south_sweden,
    w.solar_jutland,
    w.solar_zealand,
    w.solar_central_germany,
    w.solar_south_germany,
    w.temp_copenhagen,
    w.temp_aarhus,
    w.temp_berlin,
    w.temp_frankfurt,
    fu.gas_eur,
    fu.co2_eur,
    fu.gas_plant_cost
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
LEFT JOIN flow_based AS fb
    ON fb.hour_utc = p.hour_utc
LEFT JOIN forecasts AS f
    ON f.area = p.area AND f.hour_utc = p.hour_utc
LEFT JOIN weather_forecasts AS w
    ON w.hour_utc = p.hour_utc
LEFT JOIN fuels AS fu
    ON fu.day = date(p.hour_dk)
WHERE p.area IN ('DK1', 'DK2');