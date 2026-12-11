-- Number of hours per month. Expect days x 24, minus 1 in March and plus 1 in October.
SELECT
    strftime('%Y-%m', hour_dk) AS month,
    SUM(area = 'DK1') AS dk1_hours,
    SUM(area = 'DK2') AS dk2_hours
FROM prices
GROUP BY month
ORDER BY month;
