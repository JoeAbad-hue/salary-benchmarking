"""Turn the raw HR extract into an analysis-ready table, logging every change."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .simulate import FX_TO_USD

COUNTRY_MAP = {
    "united states": "United States",
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "united kingdom": "United Kingdom",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "great britain": "United Kingdom",
    "germany": "Germany",
    "de": "Germany",
    "canada": "Canada",
    "ca": "Canada",
    "australia": "Australia",
    "au": "Australia",
    "india": "India",
    "in": "India",
    "kenya": "Kenya",
    "ke": "Kenya",
}
EDU_MAP = {
    "high school": "High School",
    "secondary": "High School",
    "bachelor's": "Bachelor's",
    "bachelor's degree": "Bachelor's",
    "bachelors": "Bachelor's",
    "bsc": "Bachelor's",
    "master's": "Master's",
    "master's degree": "Master's",
    "masters": "Master's",
    "msc": "Master's",
    "mba": "Master's",
    "phd": "PhD",
    "doctorate": "PhD",
}
LEVEL_RULES = [  # first match wins
    (r"^(head of|director)\b", "L5"),
    (r"^(lead|principal|staff)\b", "L4"),
    (r"^(senior|sr\.?|snr)\b", "L3"),
    (r"^(junior|jr\.?|associate)\b", "L1"),
]


def parse_level(title: str) -> str:
    t = re.sub(r"\s+", " ", str(title).strip().lower())
    for pattern, level in LEVEL_RULES:
        if re.search(pattern, t):
            return level
    return "L2"


def _peer_median(df: pd.DataFrame, min_peers: int = 5) -> pd.Series:
    """Median salary of the same country, department and level. Groups with
    fewer than `min_peers` people fall back to country and level, because in
    a tiny group an error can be its own median and hide."""
    fine = df.groupby(["country", "department", "level"]).salary_usd
    coarse = df.groupby(["country", "level"]).salary_usd.transform("median")
    return fine.transform("median").where(fine.transform("size") >= min_peers, coarse)


class Audit:
    def __init__(self):
        self.rows = []

    def log(self, step, n_before, n_after, changed=0, note=""):
        self.rows.append(
            {"step": step, "rows_before": n_before, "rows_after": n_after, "values_changed": changed, "note": note}
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def clean(raw: pd.DataFrame, as_of: str = "2026-06-30") -> tuple[pd.DataFrame, Audit]:
    a = Audit()
    df = raw.copy()

    n = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if not c.startswith("_")])
    a.log("drop exact duplicates", n, len(df), note="the same record exported twice")

    n = len(df)
    df["job_title"] = df.job_title.str.strip().str.replace(r"\s+", " ", regex=True)
    df["country"] = df.country.str.strip().str.lower().map(COUNTRY_MAP)
    unmapped = int(df.country.isna().sum())
    df["education"] = df.education.str.strip().str.lower().map(EDU_MAP).fillna("Unknown")
    a.log(
        "standardise text fields",
        n,
        len(df),
        unmapped,
        f"country spellings mapped to 7 names ({unmapped} unmapped); education to 4 levels + Unknown",
    )

    df["level"] = df.job_title.map(parse_level)
    a.log(
        "derive level from job title",
        len(df),
        len(df),
        note=f"{raw.job_title.nunique()} distinct titles mapped to 5 levels",
    )

    n = len(df)
    df = df.dropna(subset=["annual_salary_local"])
    a.log("drop rows with no salary", n, len(df), note="the target can't be imputed")

    df["salary_usd"] = df.annual_salary_local * df.currency.map(FX_TO_USD)
    # Entry errors: compare each salary with the median of its peer group.
    ratio = df.salary_usd / _peer_median(df)
    monthly = (ratio < 0.2) & ((ratio * 12).between(0.5, 2.0))
    extra_zero = (ratio > 5) & ((ratio / 10).between(0.5, 2.0))
    df.loc[monthly, ["annual_salary_local", "salary_usd"]] *= 12
    df.loc[extra_zero, ["annual_salary_local", "salary_usd"]] /= 10
    df["salary_corrected"] = np.select([monthly, extra_zero], ["monthly x12", "extra zero /10"], "")
    a.log(
        "fix salary entry errors",
        len(df),
        len(df),
        int(monthly.sum() + extra_zero.sum()),
        f"{int(monthly.sum())} monthly figures x12, {int(extra_zero.sum())} extra zeros /10 "
        "(peer median; groups under 5 fall back to country and level)",
    )
    ratio = df.salary_usd / _peer_median(df)
    n = len(df)
    odd = (ratio < 0.4) | (ratio > 2.5)
    df = df[~odd]
    a.log("drop unexplained outliers", n, len(df), note="salary below 40% or above 250% of peer median after fixes")

    miss_yrs = df.years_experience.isna()
    df["years_experience"] = df.years_experience.fillna(df.groupby("level").years_experience.transform("median"))
    miss_rating = df.performance_rating.isna()
    df["rating_missing"] = miss_rating
    df["performance_rating"] = df.performance_rating.fillna(3)
    a.log(
        "impute missing values",
        len(df),
        len(df),
        int(miss_yrs.sum() + miss_rating.sum()),
        f"{int(miss_yrs.sum())} years of experience (level median), {int(miss_rating.sum())} ratings set to 3 and flagged",
    )

    df["tenure_years"] = ((pd.Timestamp(as_of) - pd.to_datetime(df.hire_date)).dt.days / 365.25).round(1)
    df["log_salary_usd"] = np.log(df.salary_usd)
    return df.reset_index(drop=True), a
