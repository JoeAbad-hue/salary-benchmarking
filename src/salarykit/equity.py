"""Pay-equity audit: unadjusted and adjusted gaps, a decomposition of the
gap, a check on promotion rates, and the cost of remediation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

CONTROLS = (
    "C(country) + C(department) + C(city_tier) + C(education) + np.log1p(years_experience)"
    " + performance_rating + rating_missing + remote"
)


def unadjusted_gap(df: pd.DataFrame, group: str, reference: str = "Male") -> dict:
    g, r = df[df.gender == group], df[df.gender == reference]
    return {
        "median_ratio": float(g.salary_usd.median() / r.salary_usd.median()),
        "mean_log_diff": float(g.log_salary_usd.mean() - r.log_salary_usd.mean()),
    }


def adjusted_gap(df: pd.DataFrame, with_level: bool = True):
    """OLS on log salary with job controls. The gender coefficient is the
    gap between people in the same country, department, (level), and with
    the same experience, education and rating. HC3 robust errors."""
    f = f"log_salary_usd ~ C(gender, Treatment('Male')) + {CONTROLS}" + (" + C(level)" if with_level else "")
    m = smf.ols(f, df).fit(cov_type="HC3")
    out = {}
    for g in ["Female", "Non-binary"]:
        k = f"C(gender, Treatment('Male'))[T.{g}]"
        lo, hi = m.conf_int().loc[k]
        out[g] = {
            "coef": float(m.params[k]),
            "pct": float(np.expm1(m.params[k])),
            "ci_pct": (float(np.expm1(lo)), float(np.expm1(hi))),
            "p": float(m.pvalues[k]),
            "n": int((df.gender == g).sum()),
        }
    return out, m


def oaxaca(df: pd.DataFrame, group: str = "Female", reference: str = "Male") -> dict:
    """Twofold Oaxaca-Blinder decomposition using a pooled model (Neumark).
    explained: the part due to different job, level and experience mix;
    unexplained: the part that remains between otherwise similar employees."""
    d = df[df.gender.isin([group, reference])].copy()
    f = f"log_salary_usd ~ {CONTROLS} + C(level)"
    pooled = smf.ols(f, d).fit()
    X = pooled.model.exog
    is_g = (d.gender == group).values
    beta = pooled.params.values
    explained = float((X[is_g].mean(0) - X[~is_g].mean(0)) @ beta)
    total = float(d.log_salary_usd[is_g].mean() - d.log_salary_usd[~is_g].mean())
    # contribution of each block of variables to the explained part
    names = pooled.model.exog_names
    diff = X[is_g].mean(0) - X[~is_g].mean(0)
    blocks = {}
    for i, nm in enumerate(names):
        key = nm.split("[")[0].replace("C(", "").replace(")", "") if "[" in nm else nm
        blocks[key] = blocks.get(key, 0.0) + float(diff[i] * beta[i])
    blocks.pop("Intercept", None)
    return {"total": total, "explained": explained, "unexplained": total - explained, "by_block": blocks}


def promotion_gap(df: pd.DataFrame):
    """Logistic model of being at L3 or above, given experience, education,
    department and country. An odds ratio below 1 means fewer senior roles
    at equal qualifications, a gap that level-controlled pay models hide."""
    d = df.assign(senior=(df.level >= "L3").astype(int))
    m = smf.logit(
        "senior ~ C(gender, Treatment('Male')) + np.log1p(years_experience) + C(education)"
        " + C(department) + C(country)",
        d,
    ).fit(disp=False)
    k = "C(gender, Treatment('Male'))[T.Female]"
    lo, hi = np.exp(m.conf_int().loc[k])
    return {
        "odds_ratio": float(np.exp(m.params[k])),
        "ci": (float(lo), float(hi)),
        "p": float(m.pvalues[k]),
        "senior_share": d.groupby("gender").senior.mean().to_dict(),
    }


def remediation(df: pd.DataFrame, threshold: float = 0.05) -> pd.DataFrame:
    """Fit pay on men only, predict each woman's and non-binary employee's
    'male-equivalent' pay, and propose a raise for anyone more than
    `threshold` below it, up to that figure."""
    men = df[df.gender == "Male"]
    m = smf.ols(f"log_salary_usd ~ {CONTROLS} + C(level)", men).fit()
    others = df[df.gender != "Male"].copy()
    others["male_equivalent_usd"] = np.exp(m.predict(others) + m.mse_resid / 2)
    others["gap_pct"] = others.salary_usd / others.male_equivalent_usd - 1
    others["flagged"] = others.gap_pct < -threshold
    others["raise_usd"] = np.where(
        others.flagged, others.male_equivalent_usd * (1 - threshold) - others.salary_usd, 0.0
    )
    return others


def remediation_scenarios(df: pd.DataFrame, threshold: float = 0.05) -> pd.DataFrame:
    """Compare two ways of closing the adjusted gap, by cost and by the
    adjusted gap that remains afterwards."""
    gap, _ = adjusted_gap(df)
    payroll = df.salary_usd.sum()
    rows = []

    # A. Across the board: every woman / non-binary employee gets their group's adjusted gap.
    a = df.copy()
    for g, v in gap.items():
        a.loc[a.gender == g, "salary_usd"] *= 1 / (1 + v["pct"])
    rows.append(("Across-the-board raise", a, (a.salary_usd - df.salary_usd).clip(lower=0)))

    # B. Targeted: raise only those more than `threshold` below their male-equivalent.
    r = remediation(df, threshold)
    b = df.copy()
    b.loc[r.index, "salary_usd"] += r.raise_usd
    rows.append((f"Targeted (> {threshold:.0%} below male-equivalent)", b, b.salary_usd - df.salary_usd))

    out = []
    for name, d, raise_ in rows:
        d = d.assign(log_salary_usd=np.log(d.salary_usd))
        after, _ = adjusted_gap(d)
        out.append(
            {
                "scenario": name,
                "employees_raised": int((raise_ > 0).sum()),
                "cost_usd": float(raise_.sum()),
                "cost_pct_payroll": float(raise_.sum() / payroll),
                "female_gap_after": after["Female"]["pct"],
                "female_gap_after_ci": after["Female"]["ci_pct"],
            }
        )
    return pd.DataFrame(out)
