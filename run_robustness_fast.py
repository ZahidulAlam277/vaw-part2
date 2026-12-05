#!/usr/bin/env python
"""Fast version - only run base variant to verify match with 06."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from vaw_pipeline import (ALT_TARGETS, EXCLUDE_CODES, FIXED_RF, INTERIM,
                          N_REPEATS, PROCESSED, SEED, TAB, TARGET, UK_MAP,
                          WINDOW_ALT, WINDOW_MAIN, load_unodc, log_decision,
                          phase_summary, save_fig, target_filter)
from cv import repeated_oof_r2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
np.random.seed(SEED)

# Load data
df0 = pd.read_csv(PROCESSED / "model_table.csv")
fs = json.load(open(PROCESSED / "feature_set.json"))
best_cfg = json.load(open(TAB / "best_config.json"))
GROUPS = {}
for f, g in fs["groups"].items():
    GROUPS.setdefault(g, []).append(f)
for g in GROUPS: GROUPS[g].sort()
PRUNED = fs["pruned"]
FULL = fs["full"]
assert best_cfg["fixed_rf"] == FIXED_RF

WVS = pd.read_csv(INTERIM / "wvs_country_features.csv").set_index("iso")

def build_table(window=WINDOW_MAIN, agg="mean", drop_isos=(), target=TARGET,
                around_survey=False):
    """Rebuild the merged country table under a config-driven variant."""
    t = target_filter(load_unodc(), target)
    t = t.copy()
    t["Iso3_code"] = t["Iso3_code"].replace(UK_MAP)
    t = t[~t["Iso3_code"].isin(EXCLUDE_CODES + list(drop_isos))]
    if around_survey:
        t = t.merge(WVS[["survey_year"]], left_on="Iso3_code",
                    right_index=True, how="inner")
        t = t[(t["Year"] >= t["survey_year"] - 2)
              & (t["Year"] <= t["survey_year"] + 2)]
    else:
        t = t[(t["Year"] >= window[0]) & (t["Year"] <= window[1])]
    cy = t.groupby(["Iso3_code", "Country", "Region", "Subregion", "Year"],
                   as_index=False)["VALUE"].mean()
    stat = "median" if agg == "median" else "mean"
    c = cy.groupby(["Iso3_code", "Country", "Region", "Subregion"],
                   as_index=False)["VALUE"].agg(rate=(stat), n_years="count")
    c["log_y"] = np.log1p(c["rate"])
    m = c.set_index("Iso3_code").join(WVS, how="inner")
    return m

def sets_for(no_q189=False, use="pruned"):
    base_sets = FULL if use == "full" else PRUNED
    E = [c for c in GROUPS["E"] if c in base_sets]
    C = [c for c in GROUPS["R"] + GROUPS["P"] + GROUPS["J"] if c in base_sets]
    F = [c for c in base_sets if c in GROUPS.get("E", []) or
         c in GROUPS.get("R", []) or c in GROUPS.get("P", []) or
         c in GROUPS.get("J", [])]
    if no_q189:
        C = [c for c in C if c != "p_q189"]
        F = [c for c in F if c != "p_q189"]
    return {"E": E, "cultural": C, "combined": F}

# Build base table
base_m = build_table()
print(f"Base table: {len(base_m)} countries")

# Feature sets
sets_b = sets_for()
print(f"Feature sets: E={len(sets_b['E'])}, cultural={len(sets_b['cultural'])}, combined={len(sets_b['combined'])}")

# Evaluate base variant with N_REPEATS=50 (matching 06)
d = base_m.dropna(subset=["log_y"])
y = d["log_y"].values
print(f"Data for modeling: {len(d)} countries, {d['log_y'].isna().sum()} NaN in log_y")

res = repeated_oof_r2("rf", d[sets_b["combined"]].values.astype(float), y, FIXED_RF,
                      n_repeats=N_REPEATS)
print(f"08 base combined R2 = {res['r2'].mean():.6f}")
print(f"06 best_config repeated_fixed_rf_combined_R2_mean = {best_cfg['repeated_fixed_rf_combined_R2_mean']:.6f}")
diff = abs(res['r2'].mean() - best_cfg['repeated_fixed_rf_combined_R2_mean'])
print(f"|diff| = {diff:.2e}")

if diff < 1e-9:
    print("PASS - base variant equals the 06 fixed-config result exactly")
else:
    print("FAIL - base variant does NOT equal 06 result")
    print("This means the pipeline needs to be re-run from notebook 06")

# Also test E and cultural
res_e = repeated_oof_r2("rf", d[sets_b["E"]].values.astype(float), y, FIXED_RF,
                      n_repeats=N_REPEATS)
res_c = repeated_oof_r2("rf", d[sets_b["cultural"]].values.astype(float), y, FIXED_RF,
                      n_repeats=N_REPEATS)
print(f"E R2 = {res_e['r2'].mean():.6f}")
print(f"cultural R2 = {res_c['r2'].mean():.6f}")
print(f"combined R2 = {res['r2'].mean():.6f}")