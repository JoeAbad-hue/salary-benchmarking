"""Salary prediction: peer-median baseline, linear model, tree ensembles,
and quantile models for a prediction range.

The model predicts log(USD salary) from job-related facts only. Gender and
age are deliberately excluded: a pay model that learns from them would
reproduce any existing gap, and age is close to a protected attribute in
many countries. Their effect is studied separately in salarykit.equity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

CATEGORICAL = ["country", "department", "level", "city_tier", "education"]
NUMERIC = ["years_experience", "performance_rating", "tenure_years"]
BOOLEAN = ["remote", "rating_missing"]
FEATURES = CATEGORICAL + NUMERIC + BOOLEAN
TARGET = "log_salary_usd"


def _linear():
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
            (
                "num",
                Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]),
                ["years_experience", "tenure_years"],
            ),
            ("raw", "passthrough", ["performance_rating"] + BOOLEAN),
        ]
    )
    return Pipeline([("pre", pre), ("model", RidgeCV(alphas=np.logspace(-3, 2, 20)))])


def _ordinal_pre():
    return ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
            ("rest", "passthrough", NUMERIC + BOOLEAN),
        ]
    )


def _gbm(loss="squared_error", quantile=None, seed=0):
    kw = {"quantile": quantile} if quantile is not None else {}
    model = HistGradientBoostingRegressor(
        loss=loss,
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))),
        random_state=seed,
        **kw,
    )
    return Pipeline([("pre", _ordinal_pre()), ("model", model)])


def _forest(seed=0):
    return Pipeline(
        [
            ("pre", _ordinal_pre()),
            ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
        ]
    )


MODELS = {"Ridge (one-hot, log target)": _linear, "Random forest": _forest, "Gradient boosting": _gbm}


class PeerMedian:
    """Baseline: the median salary of the same country, department and level."""

    def fit(self, X, y):
        d = X[["country", "department", "level"]].assign(y=y)
        self.table = d.groupby(["country", "department", "level"]).y.median()
        self.fallback = d.groupby(["country", "level"]).y.median()
        self.overall = float(np.median(y))
        return self

    def predict(self, X):
        key = pd.MultiIndex.from_frame(X[["country", "department", "level"]])
        p = self.table.reindex(key).values
        fb = self.fallback.reindex(pd.MultiIndex.from_frame(X[["country", "level"]])).values
        return np.where(np.isnan(p), np.where(np.isnan(fb), self.overall, fb), p)


def metrics(y_log_true, y_log_pred) -> dict:
    t, p = np.exp(y_log_true), np.exp(y_log_pred)
    ss_res = ((y_log_true - y_log_pred) ** 2).sum()
    ss_tot = ((y_log_true - y_log_true.mean()) ** 2).sum()
    return {
        "MAE (USD)": float(np.mean(np.abs(t - p))),
        "MAPE": float(np.mean(np.abs(t - p) / t)),
        "R² (log salary)": float(1 - ss_res / ss_tot),
        "within ±10%": float(np.mean(np.abs(p / t - 1) <= 0.10)),
    }


def cross_validate(train: pd.DataFrame, folds: int = 5, seed: int = 0) -> pd.DataFrame:
    X, y = train[FEATURES], train[TARGET].values
    kf = KFold(folds, shuffle=True, random_state=seed)
    rows = []
    oof = np.zeros(len(y))
    for tr, te in kf.split(X):
        oof[te] = PeerMedian().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    rows.append({"model": "Peer median (baseline)", **metrics(y, oof)})
    for name, make in MODELS.items():
        pred = cross_val_predict(make(), X, y, cv=kf)
        rows.append({"model": name, **metrics(y, pred)})
    return pd.DataFrame(rows)


def fit(train: pd.DataFrame, name: str):
    return MODELS[name]().fit(train[FEATURES], train[TARGET].values)


def fit_interval(train: pd.DataFrame, low=0.1, high=0.9):
    X, y = train[FEATURES], train[TARGET].values
    return _gbm("quantile", low).fit(X, y), _gbm("quantile", high).fit(X, y)


class ConformalRange:
    """Conformalized quantile regression (Romano et al., 2019).

    Quantile models are fitted on part of the training data; the rest is
    used to measure how often they miss and widen the range just enough to
    reach the target coverage. Raw quantile models are usually too narrow.
    """

    def __init__(self, coverage: float = 0.8, calib_share: float = 0.25, seed: int = 0):
        self.coverage, self.calib_share, self.seed = coverage, calib_share, seed

    def fit(self, train: pd.DataFrame):
        from sklearn.model_selection import train_test_split

        fit_part, cal = train_test_split(train, test_size=self.calib_share, random_state=self.seed)
        a = (1 - self.coverage) / 2
        self.lo, self.hi = fit_interval(fit_part, a, 1 - a)
        y = cal[TARGET].values
        score = np.maximum(self.lo.predict(cal[FEATURES]) - y, y - self.hi.predict(cal[FEATURES]))
        n = len(y)
        self.q = float(np.quantile(score, min(1.0, self.coverage * (1 + 1 / n))))
        return self

    def predict(self, X: pd.DataFrame, conformal: bool = True):
        q = self.q if conformal else 0.0
        return self.lo.predict(X[FEATURES]) - q, self.hi.predict(X[FEATURES]) + q


def importance(model, test: pd.DataFrame, seed: int = 0) -> pd.Series:
    r = permutation_importance(
        model, test[FEATURES], test[TARGET].values, n_repeats=10, random_state=seed, scoring="neg_mean_absolute_error"
    )
    return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)


def errors_by(test: pd.DataFrame, pred_log: np.ndarray, col: str) -> pd.DataFrame:
    d = test.assign(ape=np.abs(np.exp(pred_log) / test.salary_usd - 1))
    return d.groupby(col).agg(n=("ape", "size"), MAPE=("ape", "mean")).sort_values("MAPE")
