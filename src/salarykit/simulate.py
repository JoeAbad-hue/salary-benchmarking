"""Fictitious HR extract for a multinational company: 6,800 employees in
seven countries, eight job families and five levels.

It has the problems a real HR extract has: free-text job titles in many
spellings, education recorded several ways, country names that disagree,
salaries in local currency, duplicate rows, missing values, and entry
errors (monthly pay typed into an annual field, an extra zero).

Pay is generated from a known model, including a small unexplained gender
gap within the same role, so the pay-equity analysis can be checked against
the truth. Everything here is invented; no real person or company is
described.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Fixed planning FX rates (USD per unit of local currency).
FX_TO_USD = {"USD": 1.0, "GBP": 1.27, "EUR": 1.08, "CAD": 0.74, "AUD": 0.66, "INR": 0.012, "KES": 0.0077}
COUNTRY = {  # canonical name: (currency, pay level vs USA, share of headcount)
    "United States": ("USD", 1.00, 0.30),
    "United Kingdom": ("GBP", 0.78, 0.14),
    "Germany": ("EUR", 0.80, 0.10),
    "Canada": ("CAD", 0.78, 0.10),
    "Australia": ("AUD", 0.80, 0.08),
    "India": ("INR", 0.28, 0.18),
    "Kenya": ("KES", 0.22, 0.10),
}
COUNTRY_SPELLINGS = {
    "United States": ["United States", "USA", "US", "U.S."],
    "United Kingdom": ["United Kingdom", "UK", "U.K.", "Great Britain"],
    "Germany": ["Germany", "DE"],
    "Canada": ["Canada", "CA"],
    "Australia": ["Australia", "AU"],
    "India": ["India", "IN"],
    "Kenya": ["Kenya", "KE"],
}
FAMILIES = {  # family: (log premium vs software at the same level, base titles)
    "Software Engineering": (
        0.00,
        ["Software Engineer", "Software Developer", "Backend Engineer", "Frontend Developer", "Full Stack Engineer"],
    ),
    "Data": (-0.02, ["Data Analyst", "Data Scientist", "Data Engineer", "Machine Learning Engineer"]),
    "Product": (0.02, ["Product Manager", "Product Owner"]),
    "Sales": (-0.12, ["Sales Executive", "Account Manager", "Sales Representative"]),
    "Marketing": (-0.18, ["Marketing Specialist", "Content Marketer", "Growth Marketer"]),
    "Finance": (-0.15, ["Financial Analyst", "Accountant"]),
    "People & HR": (-0.25, ["HR Specialist", "Recruiter", "HR Business Partner"]),
    "Operations & Support": (-0.40, ["Operations Analyst", "Customer Support Specialist", "Customer Success Manager"]),
}
FAMILY_SHARE = [0.24, 0.14, 0.07, 0.13, 0.09, 0.08, 0.08, 0.17]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]
LEVEL_PREMIUM = np.array([-0.33, 0.0, 0.27, 0.50, 0.82])
EDU_PREMIUM = {"High School": -0.06, "Bachelor's": 0.0, "Master's": 0.04, "PhD": 0.08}
BASE_USD = 118_000  # US, software, L2, bachelor's, 5 years, rating 3, tier-2 city
TRUE_GAP = {"Female": -0.030, "Non-binary": -0.020, "Male": 0.0}  # unexplained, within role (log points)


def _title(rng, family, family_titles, level):
    base = rng.choice(family_titles)
    r = rng.random()
    if level in ("L3", "L4") and rng.random() < 0.08:
        t = base  # some senior staff keep an unprefixed title, so the title understates their level
    elif level == "L1":
        t = rng.choice(["Junior ", "Jr. ", "Jr ", "Associate "]) + base
    elif level == "L2":
        t = base if r < 0.8 else base + rng.choice([" II", " 2"])
    elif level == "L3":
        t = rng.choice(["Senior ", "Sr. ", "Sr ", "Snr "]) + base
    elif level == "L4":
        t = rng.choice(["Lead ", "Principal ", "Staff "]) + base
    else:
        area = {
            "Software Engineering": ["Engineering", "Software Engineering"],
            "Data": ["Data", "Data Science", "Analytics"],
            "Product": ["Product"],
            "Sales": ["Sales", "Commercial"],
            "Marketing": ["Marketing", "Growth"],
            "Finance": ["Finance", "FP&A"],
            "People & HR": ["People", "HR", "Talent"],
            "Operations & Support": ["Operations", "Customer Success", "Support"],
        }[family]
        t = rng.choice(["Head of ", "Director of ", "Director, "]) + rng.choice(area)
    # free-text noise
    if rng.random() < 0.10:
        t = t.lower()
    if rng.random() < 0.05:
        t = t.upper()
    if rng.random() < 0.06:
        t = t + " "
    return t.replace(
        "Software Engineer",
        rng.choice(["Software Engineer", "Software Eng.", "SWE"]) if rng.random() < 0.15 else "Software Engineer",
    )


def simulate(n: int = 6_800, seed: int = 2026) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    countries = list(COUNTRY)
    country = rng.choice(countries, n, p=[COUNTRY[c][2] for c in countries])
    family = rng.choice(list(FAMILIES), n, p=FAMILY_SHARE)
    gender = rng.choice(["Female", "Male", "Non-binary"], n, p=[0.45, 0.53, 0.02])
    edu = rng.choice(list(EDU_PREMIUM), n, p=[0.07, 0.55, 0.32, 0.06])
    edu = np.where((family == "Data") & (rng.random(n) < 0.25), "PhD", edu)
    yrs = np.round(np.clip(rng.gamma(2.2, 3.4, n), 0, 38), 1)

    # Seniority depends on experience, plus a representation gap: women and
    # non-binary staff are less likely to be in senior levels at equal experience.
    latent = 0.32 * np.sqrt(yrs) * 2.2 + rng.normal(0, 0.75, n) - 0.30 * (gender != "Male")
    level_idx = np.digitize(latent, [0.85, 1.80, 2.60, 3.30])  # about 18/35/28/13/6% overall
    level = np.array(LEVELS)[level_idx]

    rating = rng.choice([1, 2, 3, 4, 5], n, p=[0.03, 0.12, 0.50, 0.27, 0.08])
    tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], n, p=[0.45, 0.40, 0.15])
    remote = rng.random(n) < 0.28
    age = np.round(
        np.clip(
            22
            + yrs
            + np.select([edu == "Master's", edu == "PhD", edu == "High School"], [1.5, 4.5, -3.0], 0)
            + rng.normal(0, 2.0, n),
            18,
            67,
        )
    ).astype(int)

    fam_prem = np.array([FAMILIES[f][0] for f in family])
    log_usd = (
        np.log(BASE_USD)
        + np.log([COUNTRY[c][1] for c in country])
        + fam_prem
        + LEVEL_PREMIUM[level_idx]
        + 0.09 * (np.log1p(yrs) - np.log1p(5))
        + np.array([EDU_PREMIUM[e] for e in edu])
        + 0.05 * ((edu == "PhD") & (family == "Data"))
        + 0.022 * (rating - 3)
        + np.select([tier == "Tier 1", tier == "Tier 3"], [0.07, -0.07], 0)
        - 0.015 * remote
        + np.array([TRUE_GAP[g] for g in gender])
        + rng.normal(0, 0.09, n)
    )
    usd = np.exp(log_usd)
    currency = np.array([COUNTRY[c][0] for c in country])
    local = np.round(usd / np.array([FX_TO_USD[c] for c in currency]), -2)

    titles = [_title(rng, f, FAMILIES[f][1], lv) for f, lv in zip(family, level, strict=True)]
    hire = pd.Timestamp("2026-06-30") - pd.to_timedelta(
        (rng.uniform(0, 1, n) * np.minimum(yrs, 10) * 365.25).astype(int), unit="D"
    )

    edu_text = np.array(
        [
            rng.choice(
                {
                    "High School": ["High School", "high school", "Secondary"],
                    "Bachelor's": ["Bachelor's", "Bachelor's Degree", "bachelors", "BSc"],
                    "Master's": ["Master's", "Master's Degree", "masters", "MSc", "MBA"],
                    "PhD": ["PhD", "phd", "Doctorate"],
                }[e]
            )
            for e in edu
        ]
    )
    country_text = np.array([rng.choice(COUNTRY_SPELLINGS[c]) for c in country])

    df = pd.DataFrame(
        {
            "employee_id": [f"E{100000 + i}" for i in range(n)],
            "job_title": titles,
            "department": family,
            "country": country_text,
            "city_tier": tier,
            "remote": remote,
            "gender": gender,
            "age": age,
            "education": edu_text,
            "years_experience": yrs,
            "performance_rating": rating,
            "hire_date": hire.date,
            "currency": currency,
            "annual_salary_local": local,
            # ground truth kept for validation only; dropped before any modelling
            "_true_level": level,
            "_true_usd": usd,
        }
    )

    truth = {"rows_clean": n}
    # Entry errors
    monthly = rng.choice(n, 40, replace=False)
    df.loc[monthly, "annual_salary_local"] = np.round(df.loc[monthly, "annual_salary_local"] / 12, -1)
    extra_zero = rng.choice(np.setdiff1d(np.arange(n), monthly), 15, replace=False)
    df.loc[extra_zero, "annual_salary_local"] *= 10
    truth.update(monthly_entered=40, extra_zero=15)
    # Missing values
    for col, k in [
        ("education", 70),
        ("years_experience", 35),
        ("annual_salary_local", 20),
        ("performance_rating", 50),
    ]:
        idx = rng.choice(n, k, replace=False)
        df[col] = df[col].astype(object) if col == "education" else df[col].astype(float)
        df.loc[idx, col] = np.nan
        truth[f"missing_{col}"] = k
    # Duplicates exported twice
    dup = df.sample(60, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    truth["duplicates"] = 60
    return df, truth
