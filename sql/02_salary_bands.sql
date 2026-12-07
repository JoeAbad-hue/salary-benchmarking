-- Salary bands (USD) by country, department and level from the clean table (employees).
-- Midpoint = market median; min/max = midpoint -/+ 20%, the band width used in the Excel calculator.
SELECT country,
       department,
       level,
       count(*)                                        AS headcount,
       round(quantile_cont(salary_usd, 0.10), -2)      AS p10,
       round(quantile_cont(salary_usd, 0.25), -2)      AS p25,
       round(quantile_cont(salary_usd, 0.50), -2)      AS band_mid,
       round(quantile_cont(salary_usd, 0.75), -2)      AS p75,
       round(quantile_cont(salary_usd, 0.90), -2)      AS p90,
       round(quantile_cont(salary_usd, 0.50) * 0.8, -2) AS band_min,
       round(quantile_cont(salary_usd, 0.50) * 1.2, -2) AS band_max
FROM employees
GROUP BY ALL
HAVING count(*) >= 5          -- bands from fewer than 5 people are not published
ORDER BY country, department, level;
