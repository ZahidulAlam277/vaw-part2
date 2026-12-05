"""Cross-validation machinery for the VAW capstone (Part 2).
All comparisons use identical folds (folds depend only on n, seed, n_splits).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import (FIXED_RF, N_REPEATS, N_REPEATS_NESTED, N_BOOT_COUNTRY,
                    N_REPEATS_LOCO, RIDGE_ALPHAS, ENET_ALPHAS, RF_GRID,
                    XGB_GRID, SEED)


# ---------------------------------------------------------------- models
def make_model(kind, params=None):
    """StandardScaler -> KNNImputer(5) -> model. params override defaults.
    Scaling FIRST: KNN distances are otherwise dominated by the widest-scaled
    item. StandardScaler passes NaN through, so the imputer still sees them."""
    p = dict(params or {})
    if kind == "dummy":
        m = DummyRegressor(strategy="mean")
    elif kind == "ridge":
        m = RidgeCV(alphas=RIDGE_ALPHAS)
    elif kind == "enet":
        m = ElasticNetCV(alphas=ENET_ALPHAS, max_iter=20000, random_state=SEED)
    elif kind == "rf":
        p = {**FIXED_RF, **p}
        m = RandomForestRegressor(random_state=SEED, n_jobs=1, **p)
    elif kind == "xgb":
        m = XGBRegressor(random_state=SEED, tree_method="hist", **p)
    else:
        raise ValueError(kind)
    return Pipeline([("sc", StandardScaler()),
                     ("imp", KNNImputer(n_neighbors=5)),
                     ("m", m)])


# ---------------------------------------------------------------- repeated OOF CV
def repeated_oof_r2(kind, X, y, params=None, n_repeats=N_REPEATS, seed=SEED,
                    n_splits=5, return_per_fold=False):
    """R repeats of shuffled 5-fold. Per repeat: OOF predictions for all rows,
    pooled R2/RMSE/MAE. Returns dict with per-repeat scores, the OOF
    predictions averaged across repeats, and the per-repeat OOF matrix
    (n_repeats x n, kept so bootstrap CIs can use the same statistic)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    r2s, rmses, maes, fold_r2 = [], [], [], []
    oof_sum = np.zeros_like(y)
    oof_all = np.empty((n_repeats, len(y)))
    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.empty_like(y)
        for tr, te in kf.split(X):
            m = make_model(kind, params)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
            fold_r2.append(r2_score(y[te], oof[te]))
        oof_sum += oof
        oof_all[r] = oof
        r2s.append(r2_score(y, oof))
        rmses.append(mean_squared_error(y, oof) ** 0.5)
        maes.append(mean_absolute_error(y, oof))
    out = {"r2": np.array(r2s), "rmse": np.array(rmses), "mae": np.array(maes),
           "oof": oof_sum / n_repeats, "oof_per_repeat": oof_all}
    if return_per_fold:
        out["fold_r2"] = np.array(fold_r2)
    return out


def oof_r2(kind, X, y, params=None, seed=SEED, n_splits=5):
    """Single shuffled 5-fold partition -> OOF predictions + pooled R2."""
    return repeated_oof_r2(kind, X, y, params, n_repeats=1, seed=seed,
                           n_splits=n_splits)


# ---------------------------------------------------------------- nested CV
def nested_cv(kind, X, y, grid=None, n_repeats=N_REPEATS_NESTED, seed=SEED,
              n_splits=5, n_inner=3):
    """True nested CV: outer repeated 5-fold, inner 3-fold GridSearchCV fit
    only on the outer-train folds. Returns per-outer-fold test R2, per-repeat
    RMSE/MAE, the chosen params per fold, and OOF predictions (averaged over
    repeats, plus the per-repeat matrix for bootstrap CIs)."""
    grid = grid if grid is not None else (RF_GRID if kind == "rf" else XGB_GRID)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    scores, chosen, oof_sum = [], [], np.zeros_like(y)
    rmses, maes = [], []
    oof_all = np.empty((n_repeats, len(y)))
    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.empty_like(y)
        for tr, te in kf.split(X):
            gs = GridSearchCV(make_model(kind), grid, cv=n_inner,
                              scoring="r2", n_jobs=-1)
            gs.fit(X[tr], y[tr])
            oof[te] = gs.best_estimator_.predict(X[te])
            chosen.append({k.replace("m__", ""): v
                           for k, v in gs.best_params_.items()})
        oof_sum += oof
        oof_all[r] = oof
        scores.append(r2_score(y, oof))
        rmses.append(mean_squared_error(y, oof) ** 0.5)
        maes.append(mean_absolute_error(y, oof))
    return {"r2": np.array(scores), "params": chosen,
            "rmse": np.array(rmses), "mae": np.array(maes),
            "oof": oof_sum / n_repeats, "oof_per_repeat": oof_all}


# ---------------------------------------------------------------- comparisons
def boot_counts(n, n_boot=N_BOOT_COUNTRY, seed=SEED):
    """Country-bootstrap resample counts, shape (n_boot, n). Notebooks build this
    once and reuse it for every model/set, so all bootstrap draws stay PAIRED."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n)
                     for _ in range(n_boot)]).astype(float)


def boot_r2_draws(oof_per_repeat, y, counts):
    """Bootstrap draws of the mean-over-repeats OOF R2, shape (n_boot,).

    Same statistic as repeated_oof_r2's r2.mean(), so a CI around it brackets
    the reported point estimate. Weighted-sum form of 1 - SS_res/SS_tot:
    a bootstrap resample is just integer counts per country."""
    y = np.asarray(y, dtype=float)
    O = np.atleast_2d(np.asarray(oof_per_repeat, dtype=float))
    cy = counts @ y
    ss_tot = counts @ (y ** 2) - cy ** 2 / len(y)
    ss_res = counts @ ((y - O) ** 2).T          # (n_boot, n_repeats)
    return (1 - ss_res / ss_tot[:, None]).mean(axis=1)


def ci95(draws):
    """2.5-97.5 percentile interval of a bootstrap draw vector."""
    return tuple(np.percentile(draws, [2.5, 97.5]))


def leave_one_country_out(kind, X, y, params=None, seed=SEED,
                          n_repeats=N_REPEATS_LOCO, n_splits=5, n_jobs=-1):
    """Drop each country in turn, recompute OOF R2 as the mean over n_repeats
    repeated 5-folds (one split is far too noisy to rank countries by).
    Parallel over countries. Returns array of R2-without-country-i."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def one(i):
        keep = np.arange(len(y)) != i
        return repeated_oof_r2(kind, X[keep], y[keep], params,
                               n_repeats=n_repeats, seed=seed,
                               n_splits=n_splits)["r2"].mean()

    return np.array(Parallel(n_jobs=n_jobs)
                    (delayed(one)(i) for i in range(len(y))))


def leave_one_region_out(regions, sets, X_df, y, kind="rf", params=None,
                         seed=SEED):
    """GroupKFold-by-Region CV (one fold per region) for several feature sets.
    sets: dict name -> column list. Returns DataFrame region x set of OOF R2."""
    from sklearn.model_selection import GroupKFold
    regions = np.asarray(regions)
    n_groups = len(np.unique(regions))
    gkf = GroupKFold(n_splits=n_groups)
    rows = []
    oof_by_set = {s: np.empty(len(y)) for s in sets}
    for tr, te in gkf.split(X_df, y, groups=regions):
        for s, cols in sets.items():
            X = X_df[cols].values.astype(float)
            m = make_model(kind, params)
            m.fit(X[tr], np.asarray(y)[tr])
            oof_by_set[s][te] = m.predict(X[te])
    for s in sets:
        rows.append({"set": s, "R2": r2_score(y, oof_by_set[s])})
    return pd.DataFrame(rows)


def paired_country_bootstrap(oof_a, oof_b, y, n_boot=N_BOOT_COUNTRY, seed=SEED):
    """Paired country-bootstrap CI for the difference in OOF R2 between two models/sets.

    oof_a, oof_b: arrays of OOF predictions (can be averaged over repeats or per-repeat matrix)
    y: true target values
    Returns (point_estimate, ci_low, ci_high) for delta_R2 = R2_a - R2_b.
    """
    y = np.asarray(y, dtype=float)
    O_a = np.atleast_2d(np.asarray(oof_a, dtype=float))
    O_b = np.atleast_2d(np.asarray(oof_b, dtype=float))

    # Point estimate: mean R2 over repeats
    r2_a = np.array([r2_score(y, o) for o in O_a]).mean()
    r2_b = np.array([r2_score(y, o) for o in O_b]).mean()
    pt = r2_a - r2_b

    # Bootstrap draws using the same country resampling for both (paired)
    counts = boot_counts(len(y), n_boot, seed)
    draws_a = boot_r2_draws(O_a, y, counts)
    draws_b = boot_r2_draws(O_b, y, counts)
    delta_draws = draws_a - draws_b
    lo, hi = ci95(delta_draws)
    return pt, lo, hi


# kept for backward compatibility with any older notebooks
def loocv_r2(kind, X, y, params=None):
    """LeaveOneOut CV R2 (cross-check only)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    oof = np.empty_like(y)
    for tr, te in LeaveOneOut().split(X):
        m = make_model(kind, params)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return r2_score(y, oof)
