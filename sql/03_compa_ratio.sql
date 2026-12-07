-- Compa-ratio (salary / band midpoint) for every employee, then summarised by level and gender.
WITH bands AS (
    SELECT country, department, level, median(salary_usd) AS band_mid
    FROM employees
    GROUP BY ALL
),
cr AS (
    SELECT e.*, e.salary_usd / b.band_mid AS compa_ratio
    FROM employees e
    JOIN bands b USING (country, department, level)
)
SELECT level,
       gender,
       count(*)                                         AS headcount,
       round(avg(compa_ratio), 3)                       AS avg_compa_ratio,
       round(median(compa_ratio), 3)                    AS median_compa_ratio,
       round(avg((compa_ratio < 0.8)::INT), 3)          AS share_below_band,
       round(avg((compa_ratio > 1.2)::INT), 3)          AS share_above_band
FROM cr
GROUP BY ALL
ORDER BY level, gender;
