-- Representation and raw pay by level: share of each gender within the level,
-- and each group's median pay relative to men's at the same level.
WITH by_level AS (
    SELECT level, gender, count(*) AS headcount, median(salary_usd) AS median_usd
    FROM employees
    GROUP BY ALL
)
SELECT level,
       gender,
       headcount,
       round(headcount / sum(headcount) OVER (PARTITION BY level), 3)                      AS share_of_level,
       round(median_usd, -2)                                                                AS median_usd,
       round(median_usd / max(median_usd) FILTER (WHERE gender = 'Male') OVER (PARTITION BY level), 3) AS ratio_to_men
FROM by_level
ORDER BY level, gender;
