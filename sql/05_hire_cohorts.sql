-- Hire-year cohorts: is the company paying new hires more than tenured staff in the same role?
-- (salary compression). Uses each employee's compa-ratio within country/department/level.
WITH cr AS (
    SELECT *,
           salary_usd / median(salary_usd) OVER (PARTITION BY country, department, level) AS compa_ratio,
           year(CAST(hire_date AS DATE)) AS hire_year
    FROM employees
)
SELECT hire_year,
       count(*)                       AS headcount,
       round(avg(compa_ratio), 3)     AS avg_compa_ratio,
       round(avg(years_experience), 1) AS avg_years_experience,
       -- highest-paid employee hired that year, relative to their band
       arg_max(employee_id, compa_ratio) AS highest_compa_employee
FROM cr
GROUP BY hire_year
ORDER BY hire_year;
