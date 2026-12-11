-- Average price in EUR/MWh for each hour of the day, in Danish time.
SELECT
    strftime('%H', hour_dk) AS hour,
    ROUND(AVG(CASE WHEN area = 'DK1' THEN price_eur END), 1) AS dk1_eur,
    ROUND(AVG(CASE WHEN area = 'DK2' THEN price_eur END), 1) AS dk2_eur
FROM prices
GROUP BY hour
ORDER BY hour;
