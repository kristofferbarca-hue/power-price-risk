-- Hourly day-ahead prices in EUR/MWh, combined from the old and the new dataset.
DROP VIEW IF EXISTS prices;

CREATE VIEW prices AS
SELECT
    HourUTC AS hour_utc,
    HourDK AS hour_dk,
    PriceArea AS area,
    SpotPriceEUR AS price_eur
FROM Elspotprices

UNION ALL

SELECT
    strftime('%Y-%m-%dT%H:00:00', TimeUTC) AS hour_utc,
    strftime('%Y-%m-%dT%H:00:00', MIN(TimeDK)) AS hour_dk,
    PriceArea AS area,
    AVG(DayAheadPriceEUR) AS price_eur
FROM DayAheadPrices
GROUP BY 1, PriceArea;