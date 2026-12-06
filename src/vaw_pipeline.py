"""Shared helpers for the VAW capstone pipeline (Part 2).
Import as:  import sys; sys.path.append('../src'); from vaw_pipeline import *
All constants live in config.py; CV machinery in cv.py; plotting in plots.py.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import *  # noqa: F401,F403  (paths, SEED, windows, specs, ...)
from config import (DOCS, EXPECTED, EXCLUDE_CODES, FIG, FIXED_RF, INTERIM,
                    PROCESSED, ROOT, RAW, SEED, TAB, TARGET, UK_MAP,
                    VARIABLE_SPEC, WVS_COLS, WINDOW_ALT, WINDOW_MAIN,
                    feature_name, groups_from_spec)
from plots import clean_axes, palette, save_fig  # noqa: F401

np.random.seed(SEED)

# ---------------------------------------------------------------- loaders
def load_unodc() -> pd.DataFrame:
    """UNODC file: header is on row 3 -> header=2."""
    return pd.read_excel(UNODC_XLSX, header=2)


def load_wvs(columns=None) -> pd.DataFrame:
    """WVS Wave 7; loads only needed columns (file is 190 MB)."""
    cols = columns or WVS_COLS
    return pd.read_csv(WVS_CSV, usecols=cols)


def ordered_features(fs: dict, which: str = "pruned") -> list:
    """feature_set.json -> canonical modelling order: E, R, P, J, sorted inside
    each group. 06/07/08 all build their X from this, so the same feature set
    means the same columns in the same order everywhere (random forests draw
    random feature subsets by position, so order changes the fitted trees)."""
    return [c for g in ("E", "R", "P", "J")
            for c in sorted(c for c, gg in fs["groups"].items()
                            if gg == g and c in fs[which])]


def target_filter(df: pd.DataFrame, spec=None) -> pd.DataFrame:
    """Apply a UNODC target spec (default: primary rape-rate target)."""
    spec = spec or TARGET
    m = pd.Series(True, index=df.index)
    for col, val in spec.items():
        m &= df[col] == val
    return df[m].copy()


# ---------------------------------------------------------------- recoding
def recode_negatives(df: pd.DataFrame) -> pd.DataFrame:
    """WVS missing codes -1..-5 -> NaN. Applied to Q-columns only."""
    out = df.copy()
    qcols = [c for c in out.columns if c.startswith("Q")]
    out[qcols] = out[qcols].mask(out[qcols] < 0)
    return out


def weighted_mean_df(df: pd.DataFrame, cols, cty_col, w_col) -> pd.DataFrame:
    """Vectorized weighted country means, NaN pairs excluded, no groupby.apply."""
    w = df[w_col]
    num = df[cols].mul(w, axis=0).where(df[cols].notna()).groupby(df[cty_col]).sum()
    den = pd.DataFrame({c: w.mask(df[c].isna()) for c in cols}) \
        .groupby(df[cty_col]).sum()
    return num.div(den, axis=0)


def weighted_mean(s: pd.Series, w: pd.Series) -> float:
    """Weighted mean ignoring NaN pairs (kept for small ad-hoc uses)."""
    m = s.notna() & w.notna()
    if not m.any():
        return np.nan
    return np.average(s[m], weights=w[m])


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha over complete cases of the item DataFrame."""
    x = items.dropna()
    k = x.shape[1]
    if k < 2 or len(x) < 10:
        return np.nan
    var_sum = x.var(axis=0, ddof=1).sum()
    var_tot = x.sum(axis=1).var(ddof=1)
    return k / (k - 1) * (1 - var_sum / var_tot)


def alpha_if_dropped(items: pd.DataFrame) -> pd.Series:
    """Cronbach alpha of the item set with each item removed in turn."""
    return pd.Series({c: cronbach_alpha(items.drop(columns=[c]))
                      for c in items.columns})


def item_total_corr(items: pd.DataFrame) -> pd.Series:
    """Corrected item-total correlation (item vs sum-of-others)."""
    x = items.dropna()
    return pd.Series({c: x[c].corr(x.sum(axis=1) - x[c]) for c in x.columns})


# ---------------------------------------------------------------- misc
def phase_summary(title: str, lines: list):
    """Print the short end-of-phase summary required by the project plan."""
    print("\n" + "=" * 60)
    print(f"PHASE SUMMARY — {title}")
    print("=" * 60)
    for ln in lines:
        print(" •", ln)
    print("=" * 60 + "\n")


def check_soft(label, ok, detail=""):
    """Soft expectation check: prints PASS or a WARNING, never raises."""
    print(("PASS  " if ok else "WARNING") + f" - {label} {detail}".rstrip())


def log_decision(what: str, why: str, when: str):
    """Append one methodological decision to docs/decisions.md, once per exact text."""
    path = DOCS / "decisions.md"
    entry = f"- **{what}** — why: {why} — decided: {when}"
    if path.exists() and entry in path.read_text(encoding="utf-8"):
        print("already logged:", what)
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n{entry}\n")
    print("logged decision:", what)


def clear_outputs(prefix: str):
    """Delete stale figures/prefix_*.png so reruns don't accumulate old plots."""
    for p in FIG.glob(f"{prefix}_*.png"):
        p.unlink()
    print(f"cleared {len(list(FIG.glob(f'{prefix}_*.png')))} stale figures for {prefix}")


def load_base_case():
    """
    Single source of truth for the base-case X, y, feature sets, and region dummies.
    Used by both notebook 06 (modeling) and notebook 08 (robustness base variant)
    so they produce bitwise-identical results.
    Returns: df, y, FEATS, REG, GROUPS, sets_dict
    """
    import json
    df = pd.read_csv(PROCESSED / "model_table.csv")
    fs = json.load(open(PROCESSED / "feature_set.json"))
    FEATS = ordered_features(fs, "pruned")
    df = pd.concat([df, pd.get_dummies(df["Region"], prefix="reg", drop_first=True)],
                   axis=1)
    REG = [c for c in df.columns if c.startswith("reg_")]
    y = df["log_rape_rate"].values

    GROUPS = {}
    for f, g in fs["groups"].items():
        if f in fs["pruned"]:
            GROUPS.setdefault(g, []).append(f)
    for g in GROUPS:
        GROUPS[g].sort()

    sets_dict = {
        "E": GROUPS["E"],
        "R": GROUPS["R"],
        "P": GROUPS["P"],
        "J": GROUPS["J"],
        "cultural": GROUPS["R"] + GROUPS["P"] + GROUPS["J"],
        "combined": FEATS,
        "E+Region": GROUPS["E"] + REG,
        "Region-only": REG,
        "cultural+Region": GROUPS["R"] + GROUPS["P"] + GROUPS["J"] + REG,
    }
    return df, y, FEATS, REG, GROUPS, sets_dict
