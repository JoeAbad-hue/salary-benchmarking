-- Data-quality profile of the raw HR extract (table: hr_raw).
-- One row per check, so the result can be tracked over time.
WITH dup AS (
    SELECT count(*) - count(DISTINCT (employee_id, job_title, country, annual_salary_local, hire_date)) AS n
    FROM hr_raw
),
peer AS (
    SELECT *,
           annual_salary_local / median(annual_salary_local) OVER (PARTITION BY currency, department) AS ratio
    FROM hr_raw
    WHERE annual_salary_local IS NOT NULL
)
SELECT 'rows'                          AS check_name, count(*)::BIGINT AS value FROM hr_raw
UNION ALL SELECT 'duplicate rows',              (SELECT n FROM dup)
UNION ALL SELECT 'distinct job titles',         count(DISTINCT job_title) FROM hr_raw
UNION ALL SELECT 'distinct country spellings',  count(DISTINCT country) FROM hr_raw
UNION ALL SELECT 'distinct education values',   count(DISTINCT education) FROM hr_raw
UNION ALL SELECT 'missing salary',              count(*) FILTER (WHERE annual_salary_local IS NULL) FROM hr_raw
UNION ALL SELECT 'missing years_experience',    count(*) FILTER (WHERE years_experience IS NULL) FROM hr_raw
UNION ALL SELECT 'missing education',           count(*) FILTER (WHERE education IS NULL) FROM hr_raw
UNION ALL SELECT 'missing performance_rating',  count(*) FILTER (WHERE performance_rating IS NULL) FROM hr_raw
UNION ALL SELECT 'salary < 20% of dept median (likely monthly)', count(*) FILTER (WHERE ratio < 0.2) FROM peer
UNION ALL SELECT 'salary > 5x dept median (likely extra zero)',  count(*) FILTER (WHERE ratio > 5) FROM peer;
