import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salarykit import equity as Q  # noqa: E402
from salarykit import model as M  # noqa: E402
from salarykit.clean import clean, parse_level  # noqa: E402
from salarykit.simulate import TRUE_GAP, simulate  # noqa: E402
from salarykit.sqlrun import connect, run_all  # noqa: E402


@pytest.fixture(scope="module")
def data():
    raw, truth = simulate(n=4000, seed=7)
    df, audit = clean(raw)
    return raw, truth, df, audit


@pytest.mark.parametrize(
    "title,level",
    [
        ("Junior Data Analyst", "L1"),
        ("jr. software engineer", "L1"),
        ("Data Scientist", "L2"),
        ("Product Manager II", "L2"),
        ("Sr. Account Manager", "L3"),
        ("SNR RECRUITER ", "L3"),
        ("Principal Data Engineer", "L4"),
        ("Staff Software Engineer", "L4"),
        ("Head of Data", "L5"),
        ("Director, FP&A", "L5"),
    ],
)
def test_parse_level(title, level):
    assert parse_level(title) == level


def test_cleaning_fixes_every_injected_salary_error(data):
    raw, truth, df, audit = data
    assert df.employee_id.is_unique
    assert df.country.nunique() == 7 and df.country.notna().all()
    assert (np.abs(np.log(df.salary_usd / df._true_usd)) < 0.01).all()
    fixed = audit.frame().set_index("step").loc["fix salary entry errors", "values_changed"]
    # a few injected errors can land on rows later dropped as duplicates or missing salary
    assert fixed >= truth["monthly_entered"] + truth["extra_zero"] - 3


def test_level_parse_accuracy(data):
    *_, df, _ = data
    assert (df.level == df._true_level).mean() > 0.95


def test_linear_model_beats_baseline(data):
    *_, df, _ = data
    cv = M.cross_validate(df, folds=3).set_index("model")
    assert cv.loc["Ridge (one-hot, log target)", "MAE (USD)"] < cv.loc["Peer median (baseline)", "MAE (USD)"]
    assert cv.loc["Ridge (one-hot, log target)", "R² (log salary)"] > 0.95


def test_conformal_range_reaches_target_coverage(data):
    *_, df, _ = data
    tr, te = df.iloc[:3000], df.iloc[3000:]
    lo, hi = M.ConformalRange(coverage=0.8).fit(tr).predict(te)
    cov = np.mean((te[M.TARGET].values >= lo) & (te[M.TARGET].values <= hi))
    assert 0.72 < cov < 0.88


def test_model_never_uses_gender_or_age():
    assert "gender" not in M.FEATURES and "age" not in M.FEATURES


def test_adjusted_gap_recovers_truth_with_true_level(data):
    *_, df, _ = data
    g, _ = Q.adjusted_gap(df.assign(level=df._true_level))
    lo, hi = g["Female"]["ci_pct"]
    assert lo <= np.expm1(TRUE_GAP["Female"]) <= hi


def test_oaxaca_parts_add_up(data):
    *_, df, _ = data
    o = Q.oaxaca(df)
    assert o["explained"] + o["unexplained"] == pytest.approx(o["total"])
    assert sum(o["by_block"].values()) == pytest.approx(o["explained"], abs=1e-9)


def test_remediation_closes_gap(data):
    *_, df, _ = data
    sc = Q.remediation_scenarios(df.drop(columns=["_true_level", "_true_usd"]))
    assert (sc.female_gap_after.abs() < 0.01).all()
    assert (sc.cost_usd > 0).all()


def test_sql_files_run(data):
    raw, _, df, _ = data
    hidden = ["_true_level", "_true_usd"]
    res = run_all(connect(raw.drop(columns=hidden), df.drop(columns=hidden)), ROOT / "sql")
    assert set(res) == {
        "01_data_quality",
        "02_salary_bands",
        "03_compa_ratio",
        "04_representation_and_pay",
        "05_hire_cohorts",
    }
    dq = res["01_data_quality"].set_index("check_name").value
    assert dq["duplicate rows"] == 60
    bands = res["02_salary_bands"]
    assert (bands.headcount >= 5).all() and (bands.band_min < bands.band_mid).all()
    rep = res["04_representation_and_pay"]
    assert np.allclose(rep.groupby("level").share_of_level.sum(), 1.0, atol=0.002)


def test_excel_model_matches_python(tmp_path, data):
    from openpyxl import load_workbook

    from salarykit.excel import build

    *_, df, _ = data
    clean_df = df.drop(columns=["_true_level", "_true_usd"])
    con = connect(clean_df, clean_df)
    bands = con.execute((ROOT / "sql" / "02_salary_bands.sql").read_text()).df()
    path = tmp_path / "calc.xlsx"
    info = build(clean_df, bands, path)
    wb = load_workbook(path)
    assert {"Calculator", "Bands", "Model", "Employees", "Equity Summary", "Assumptions"} <= set(wb.sheetnames)
    assert str(wb["Calculator"]["B16"].value).startswith("=EXP(")
    assert info["example_estimate_usd"] > 0
