# Salary Benchmarking, Prediction and Pay-Equity Audit

**Python · SQL (DuckDB) · Jupyter · Excel · scikit-learn · statsmodels**

A multinational has 6,800 employees in 7 countries. This project answers three questions a compensation team asks every year:

1. **What should a role pay?** A salary model with a calibrated range, used for offers and band reviews.
2. **What are our salary bands, and who sits outside them?** SQL band tables and compa-ratios, plus an Excel calculator the HR team can use without Python.
3. **Are we paying women and non-binary employees fairly for the same work?** A pay-equity audit with a cost to fix any gap.

> **All data is fictitious.** `src/salarykit/simulate.py` generates an HR extract for an invented company. It describes no real person or organisation. Because the data is simulated, the true pay structure, including a small unexplained gender gap, is known, so every method can be checked against it.

## Project contents

| Deliverable | What it shows |
|---|---|
| [`notebooks/01_data_cleaning_and_eda.ipynb`](notebooks/01_data_cleaning_and_eda.ipynb) | SQL data profiling; cleaning of 1,183 free-text job titles, 18 country spellings and 15 education labels; salary entry-error fixes; exploratory charts |
| [`notebooks/02_salary_model.ipynb`](notebooks/02_salary_model.ipynb) | Four models compared by cross-validation, a test-set evaluation, a conformal prediction range, error analysis, permutation importance, a fairness check and a model card |
| [`notebooks/03_pay_equity_audit.ipynb`](notebooks/03_pay_equity_audit.ipynb) | Raw and adjusted gaps, Oaxaca-Blinder decomposition, promotion odds, remediation costs, and a check against the truth |
| [`sql/`](sql/) | Five DuckDB queries: data-quality profile, salary bands, compa-ratios, representation by level, hire-year cohorts (CTEs, window functions, `FILTER`, `quantile_cont`, `arg_max`) |
| [`excel/Salary_Band_Calculator.xlsx`](excel/Salary_Band_Calculator.xlsx) | Live-formula workbook: role calculator with drop-downs, bands, model coefficients, 6,780 employee compa-ratios, and an equity summary (21,000+ formulas, no hard-coded results) |
| `src/salarykit/` | The reusable code the notebooks call, covered by 20 tests |

## Dataset

The raw extract (`data/raw/hr_extract.csv`) has 6,860 rows. The clean table (`data/processed/employees_clean.csv`) has 6,780.

| Column | Description |
|---|---|
| employee_id | Unique ID |
| job_title | Free text, e.g. "Sr. Data Scientist", "JR. PRODUCT OWNER ", "Director, FP&A" |
| department | Software Engineering, Data, Product, Sales, Marketing, Finance, People & HR, Operations & Support |
| country | 7 countries, recorded 18 ways ("USA", "U.S.", "United States"…) |
| city_tier | Tier 1 (major hub) to Tier 3 |
| remote | Fully remote flag |
| gender | Female, Male, Non-binary. **Used only in the audit, never in the model** |
| age | Age in years. **Not used in the model** |
| education | High School, Bachelor's, Master's or PhD, recorded 15 ways |
| years_experience | Total professional experience |
| performance_rating | 1 to 5 (missing for some recent hires) |
| hire_date | Date joined |
| currency, annual_salary_local | Base salary in local currency (USD, GBP, EUR, CAD, AUD, INR, KES) |

**Problems built into the raw extract:** 60 duplicate rows, missing values, 40 salaries entered as monthly figures, 15 with an extra zero, inconsistent labels, and senior staff whose titles omit their level.

## Key findings

### 1. Cleaning

Every salary entry error was found and fixed, and all 6,780 cleaned salaries are within 1% of the truth. Level parsed from job titles is right for **96.5%** of employees. The misses are senior staff with plain titles, which matters in finding 4.

![Salary by country](reports/figures/salary_by_country.png)

### 2. The salary model: a simple model wins, and the range is calibrated

| Model (5-fold CV, training set) | MAE (USD) | MAPE | R² (log) | Within ±10% |
|---|---|---|---|---|
| Peer median (baseline) | 9,922 | 10.9% | 0.956 | 55% |
| **Ridge (one-hot, log target)** | **7,521** | **8.2%** | **0.974** | **69%** |
| Random forest | 9,167 | 10.1% | 0.964 | 59% |
| Gradient boosting | 8,038 | 8.9% | 0.971 | 65% |

- On the untouched test set, Ridge gets a MAE of **$7,597** and a MAPE of 8.1%, against $9,940 for the baseline.
- **Pay is multiplicative, so a log-linear model fits it best.** The random forest has a respectable R², but its error in dollars is 22% larger. That's why the table reports error in dollars and percent, not just R².
- **The P10 to P90 range is calibrated with conformal prediction.** Raw quantile models covered only 66.9% of test salaries against an 80% target. Calibrated, they cover **80.6%**.
- **Country, level and department drive about 93% of the importance.** Experience works mainly by moving people up levels.

![Predicted vs actual](reports/figures/model_pred_vs_actual.png)

### 3. The equity audit: a small pay gap, and a bigger promotion gap

| | Women vs men |
|---|---|
| Raw median pay | 89.4% of men's |
| **Adjusted gap (same job and level)** | **-3.5%** (95% CI -4.1% to -3.0%) |
| Adjusted gap, level not controlled | -11.0% |
| Share of raw gap explained by job mix (Oaxaca-Blinder) | 71%, almost all of it **level** |
| Odds of being at L3+ with equal qualifications | **0.53×** (95% CI 0.47 to 0.59) |

![Representation by level](reports/figures/representation_by_level.png)

**The bigger issue is progression, not pay within a level.** Fixing pay within each level is cheap: a targeted adjustment closes the adjusted gap for **1.42% of payroll** (1,596 people). An across-the-board raise costs 1.61%. Promotion practice needs its own review.

### 4. The audit checked against the truth

| Level control based on | Female gap estimate | 95% CI | True gap |
|---|---|---|---|
| Job title | -3.5% | -4.1% to -3.0% | -3.0% (just outside) |
| **True grade** | **-2.9%** | **-3.3% to -2.4%** | **-3.0% (inside)** |

Title-based levels slightly **overstate** the gap. Senior staff with plain titles get coded as L2 and look overpaid for that level, and more of them are men. **A real audit should use the HRIS grade field.**

## The Excel calculator

The `Calculator` sheet takes a role through drop-downs: country, department, level, city tier, education, experience, rating and remote. It returns:
- the model estimate with its P10 to P90 range, in USD and local currency
- the band minimum, midpoint and maximum
- for a proposed offer, its compa-ratio and its position in the band

The example (UK, Data, L3, Tier 1, Master's, 8 years) gives **$137,206** (range $119,073 to $158,100) against a band midpoint of $120,700. The model's coefficients are exported from Python, and the workbook reproduces the Python prediction to the dollar. Yellow cells are inputs, blue text is hard-coded data, black is formulas, and green is a link to another sheet.

## Why it differs from a typical salary-prediction notebook

- **No protected attributes as model inputs.** A model trained on gender or race learns, and then repeats, the pay gaps in its training data. Here gender is the subject of an audit instead.
- **Log target and a baseline.** Every model has to beat what HR would do without one (the peer median), and errors are reported in dollars.
- **No leakage.** Encoding and scaling happen inside cross-validation pipelines, and the test set is used once.
- **Ranges, not just point estimates**, with coverage checked on the test set.
- **A decision at the end:** what to pay, what fixing the gap costs, and where to look next.

## Limitations

- **Base salary only.** No bonus, equity or benefits.
- **FX rates are fixed planning rates**, and pay isn't adjusted for purchasing power.
- **Cross-sectional.** It can't separate pay set at hiring from pay drift afterwards. A longitudinal panel would.
- **The non-binary group is small (124),** so its estimates are wide.
- **Fictitious data.** On a real extract, start with notebook 1's profiling and expect different problems.

## Run it

```bash
pip install -r requirements.txt
python -m ipykernel install --user --name python3
python scripts/make_notebooks.py      # (re)write the notebooks
python scripts/build_all.py           # data -> cleaning -> SQL outputs -> Excel -> execute notebooks
python -m pytest -q
```

CI: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff`, the tests and the full rebuild, including notebook execution, on Python 3.11 and 3.12.

```
data/raw/            hr_extract.csv, ground_truth_simulation_only.csv (validation only), injected_issues.json
data/processed/      employees_clean.csv
sql/                 01 to 05 DuckDB queries; results in reports/sql/
notebooks/           01 cleaning & EDA, 02 salary model, 03 pay-equity audit (executed)
excel/               Salary_Band_Calculator.xlsx
src/salarykit/       simulate, clean, model, equity, sqlrun, excel
reports/             figures/, sql/, cleaning_audit.csv
tests/               20 tests
```
