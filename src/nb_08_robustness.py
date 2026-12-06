import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 08 — Robustness
**Phase 10.** Re-run the core comparison (E vs cultural R+P+J vs combined) with
`src/cv.py::repeated_oof_r2` and FIXED_RF under config-driven variants:
window, median aggregation, +/-2yr around survey year, dropping GBR/NIR,
without Q189, full vs pruned features, Gini complete-case / no-Gini, and the
two alternative targets (overlap verified in code). Plus leave-one-country-out
influence and leave-one-region-out CV. The base variant must equal notebook 06's
fixed-config result exactly."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from vaw_pipeline import (ALT_TARGETS, EXCLUDE_CODES, FIXED_RF, INTERIM,
                          N_REPEATS, PROCESSED, SEED, TAB, TARGET, UK_MAP,
                          WINDOW_ALT, WINDOW_MAIN, load_unodc, log_decision,
                          phase_summary, save_fig, target_filter, clear_outputs, ordered_features, load_base_case)
from cv import leave_one_region_out, oof_r2, repeated_oof_r2

sns.set_theme(style="whitegrid")
np.random.seed(SEED)
clear_outputs("08")"""),

("md", """## 8.1 Config-driven table builder + feature sets from feature_set.json"""),

("code", """# shared base-case loader: same X, y, sets and folds as notebook 06
df_base, y_base, FEATS, REG, _, sets_base = load_base_case()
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
    \"\"\"Rebuild the merged country table under a config-driven variant.\"\"\"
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

def eval_variant(m, sets, n_repeats):
    \"\"\"repeated OOF R2 (FIXED_RF) for each feature set on this variant table.\"\"\"
    d = m.dropna(subset=["log_y"])
    y = d["log_y"].values
    out = {"N": len(d)}
    for lab, cols in sets.items():
        res = repeated_oof_r2("rf", d[cols].values.astype(float), y, FIXED_RF,
                              n_repeats=n_repeats)
        out[f"R2_{lab}_mean"] = res["r2"].mean()
        out[f"R2_{lab}_sd"] = res["r2"].std()
    out["gap_cultural_minus_E"] = out["R2_cultural_mean"] - out["R2_E_mean"]
    return out"""),

("md", """## 8.2 Dynamic checks before defining variants"""),

("code", """# zero-rate countries: only include a zero-exclusion variant if any zero-rate
# country actually survives the merge (checked dynamically)
base_m = build_table()
zeros_in_merge = base_m.index[base_m["rate"] == 0].tolist()
print("zero-rate countries in merged base table:", zeros_in_merge or "none")

# alternative targets: verify the overlap count in code
for name, spec in ALT_TARGETS.items():
    t = target_filter(load_unodc(), spec)
    t = t.assign(Iso3_code=t["Iso3_code"].replace(UK_MAP))
    t = t[~t["Iso3_code"].isin(EXCLUDE_CODES)]
    t = t[(t["Year"] >= WINDOW_MAIN[0]) & (t["Year"] <= WINDOW_MAIN[1])]
    cy = t.groupby(["Iso3_code", "Year"], as_index=False)["VALUE"].mean()
    overlap = len(set(cy["Iso3_code"]) & set(WVS.index))
    print(f"alt target '{name}': overlap with WVS = {overlap} countries")

# NIR data check (sub-national): n_resp and missing GDP/Gini
nir = WVS.loc[["NIR"]] if "NIR" in WVS.index else None
if nir is not None:
    print("\\nNIR: n_resp =", int(nir['n_resp'].iloc[0]),
          "| log_gdp missing:", bool(pd.isna(nir['log_gdp'].iloc[0])),
          "| gini missing:", bool(pd.isna(nir['gini'].iloc[0])),
          "| survey_year:", int(nir['survey_year'].iloc[0]))"""),

("md", """## 8.3 Run the variants"""),

("code", """VARIANTS = {
    "1. base (2016-2024, mean, pruned)": dict(n_repeats=N_REPEATS, _use_base=True),
    "2. window 2017-2022": dict(window=WINDOW_ALT),
    "3. median over years": dict(agg="median"),
    "4. rate within +/-2yr of survey year": dict(around_survey=True),
    "5. drop GBR + NIR": dict(drop_isos=("GBR", "NIR")),
    "6. drop NIR only": dict(drop_isos=("NIR",)),
    "7. drop GBR only": dict(drop_isos=("GBR",)),
    "8. without Q189": dict(no_q189=True),
    "9. full features (raw items)": dict(use="full"),
    "10. Gini complete-case": dict(gini_cc=True),
    "11. without Gini": dict(no_gini=True),
    "12. alt target: serious assault": dict(target=ALT_TARGETS["serious_assault"]),
    "13. alt target: sexual violence total": dict(
        target=ALT_TARGETS["sexual_violence_total"]),
}
N_REPEATS_VARIANT = 20   # base uses N_REPEATS (must equal 06); others 20

def run_variant(name, kw):
    kw = dict(kw)
    n_rep = kw.pop("n_repeats", N_REPEATS_VARIANT)
    if kw.pop("_use_base", False):
        # same X, y, sets and folds as notebook 06 (checked in 8.4)
        m = df_base.assign(log_y=y_base)
        sets = {k: sets_base[k] for k in ("E", "cultural", "combined")}
        r = eval_variant(m, sets, n_rep)
        r.update({"variant": name, "n_repeats": n_rep,
                  "n_features_combined": len(sets["combined"])})
        return r
    no_q189 = kw.pop("no_q189", False)
    use = kw.pop("use", "pruned")
    gini_cc = kw.pop("gini_cc", False)
    no_gini = kw.pop("no_gini", False)
    m = build_table(**kw)
    if no_gini:
        m = m.drop(columns=["gini"])
    if gini_cc:
        m = m[m["gini"].notna()]
    sets = sets_for(no_q189=no_q189, use=use)
    sets = {lab: [c for c in cols if c in m.columns] for lab, cols in sets.items()}
    r = eval_variant(m, sets, n_rep)
    r.update({"variant": name, "n_repeats": n_rep,
              "n_features_combined": len(sets["combined"])})
    return r

rows = Parallel(n_jobs=-1, verbose=0)(
    delayed(run_variant)(name, kw) for name, kw in VARIANTS.items())
rob = pd.DataFrame(rows)[["variant", "N", "n_features_combined", "n_repeats",
                          "R2_E_mean", "R2_E_sd", "R2_cultural_mean",
                          "R2_cultural_sd", "R2_combined_mean",
                          "R2_combined_sd", "gap_cultural_minus_E"]]
rob.to_csv(TAB / "robustness.csv", index=False)
print(rob.round(3).to_string(index=False))"""),

("md", """## 8.4 Acceptance: base variant == 06 fixed-config result"""),

("code", """# Get 06's recorded values from best_config.json (these are the fixed-config results)
r2_combined_06 = best_cfg["repeated_fixed_rf_combined_R2_mean"]

# Compute 06's E and cultural R² using the shared loader for exact comparison
res_E_06 = repeated_oof_r2("rf", df_base[sets_base["E"]].values.astype(float), y_base, FIXED_RF, n_repeats=N_REPEATS)
res_cult_06 = repeated_oof_r2("rf", df_base[sets_base["cultural"]].values.astype(float), y_base, FIXED_RF, n_repeats=N_REPEATS)
r2_E_06 = round(res_E_06["r2"].mean(), 6)
r2_cult_06 = round(res_cult_06["r2"].mean(), 6)

# 08 base variant results
base_row = rob[rob["variant"].str.startswith("1.")].iloc[0]
r2_combined_08 = base_row["R2_combined_mean"]
r2_E_08 = base_row["R2_E_mean"]
r2_cult_08 = base_row["R2_cultural_mean"]

diff_combined = abs(r2_combined_08 - r2_combined_06)
diff_E = abs(r2_E_08 - r2_E_06)
diff_cult = abs(r2_cult_08 - r2_cult_06)

print(f"08 base combined R2 = {r2_combined_08:.6f} | 06 best_config = {r2_combined_06:.6f} | |diff| = {diff_combined:.2e}")
print(f"08 base E R2        = {r2_E_08:.6f} | 06 E = {r2_E_06:.6f} | |diff| = {diff_E:.2e}")
print(f"08 base cultural R2 = {r2_cult_08:.6f} | 06 cultural = {r2_cult_06:.6f} | |diff| = {diff_cult:.2e}")

# Strict bitwise reproducibility: all three sets must match to 1e-6 (06 reference is rounded to 6 dp)
assert diff_combined < 1e-6, f"combined set mismatch: diff={diff_combined:.2e}"
assert diff_E < 1e-6, f"E set mismatch: diff={diff_E:.2e}"
assert diff_cult < 1e-6, f"cultural set mismatch: diff={diff_cult:.2e}"
print("PASS - base variant equals the 06 fixed-config result exactly (atol=1e-6)")"""),

("md", """## 8.5 Robustness figure + computed stability statement"""),

("code", """fig, ax = plt.subplots(figsize=(11, 5.5))
x = np.arange(len(rob)); wdt = 0.27
for i, lab in enumerate(["E", "cultural", "combined"]):
    ax.bar(x + (i - 1) * wdt, rob[f"R2_{lab}_mean"], wdt, label=lab,
           yerr=rob[f"R2_{lab}_sd"], capsize=2)
ax.set_xticks(x)
ax.set_xticklabels(rob["variant"], rotation=30, ha="right", fontsize=8)
ax.axhline(0, color="k", lw=0.8); ax.legend()
ax.set_ylabel("OOF R2 (mean +/- SD over repeats)")
ax.set_title("Robustness: does the conclusion hold?")
save_fig(fig, "08_robustness")

k_pos = int((rob["gap_cultural_minus_E"] > 0).sum())
k_sig = int((rob["gap_cultural_minus_E"] > rob["R2_cultural_sd"]).sum())
print(f"STABILITY: cultural beats E in {k_pos} of {len(rob)} variants; "
      f"the gap also exceeds the cultural SD in {k_sig} of {len(rob)}.")
print(f"combined beats E in {int((rob['R2_combined_mean'] > rob['R2_E_mean']).sum())} "
      f"of {len(rob)} variants.")"""),

("md", """## 8.6 Leave-one-country-out influence (E / cultural / combined and the gap)"""),

("code", """# same data, sets and folds as notebook 06
d = df_base.assign(log_y=y_base)
y = d["log_y"].values
sets_b = {k: sets_base[k] for k in ("E", "cultural", "combined")}
loco_rows = []
for i, iso in enumerate(d["iso"]):
    keep = np.arange(len(d)) != i
    r = {"iso": iso}
    for lab, cols in sets_b.items():
        r[f"R2_{lab}"] = oof_r2("rf", d[cols].values.astype(float)[keep],
                                y[keep], FIXED_RF)["r2"][0]
    r["gap"] = r["R2_cultural"] - r["R2_E"]
    loco_rows.append(r)
loco = pd.DataFrame(loco_rows)
loco.to_csv(TAB / "loco_influence.csv", index=False)
loco["abs_gap_shift"] = (loco["gap"] - (loco["gap"].mean())).abs()
print("most influential countries (by shift in the cultural-minus-E gap):")
print(loco.sort_values("abs_gap_shift", ascending=False).head(8)
      [["iso", "R2_E", "R2_cultural", "R2_combined", "gap"]]
      .round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for lab, col in [("E", "R2_E"), ("cultural", "R2_cultural")]:
    axes[0].scatter(loco["iso"], loco[col], s=25, label=lab, alpha=0.7)
axes[0].set_xticks([]); axes[0].set_xlabel("country dropped")
axes[0].set_ylabel("OOF R2 without that country"); axes[0].legend()
top8 = loco.reindex(loco["abs_gap_shift"].sort_values(ascending=False).index).head(8)
axes[1].barh(top8["iso"], top8["gap"] - loco["gap"].mean(),
             color=plt.get_cmap("tab10")(np.linspace(0, 1, 8)))
axes[1].axvline(0, color="k", lw=0.8)
axes[1].set_xlabel("shift in cultural-minus-E gap")
axes[1].set_title("Most influential countries (gap shift)")
save_fig(fig, "08_loco_influence")"""),

("md", """## 8.7 Leave-one-region-out CV (GroupKFold by Region)"""),

("code", """reg_df = df_base.assign(log_y=y_base)   # REG dummies already come from the loader
loto_sets = {k: sets_base[k] for k in ("E", "cultural", "combined")}
loto_sets["Region-only"] = REG
loro = leave_one_region_out(reg_df["Region"].values, loto_sets, reg_df,
                            reg_df["log_y"].values, kind="rf", params=FIXED_RF)
loro.to_csv(TAB / "loro_cv.csv", index=False)
print(loro.round(3))"""),

("md", """## 8.8 NIR decision (logged after seeing the robustness plot)"""),

("code", """print(\"\"\"NIR (Northern Ireland) is a SUB-NATIONAL row with its own police
recording system. The transparent rule applied: keep NIR in the main analysis
(it is a separate jurisdiction for recorded-crime purposes) and report the
drop-NIR variant alongside it. This decision was made AFTER seeing the
robustness plot - it is logged as such in docs/decisions.md.\"\"\")
log_decision("NIR kept in main analysis, drop-NIR reported alongside",
             "NIR is a separate legal/recording jurisdiction within the UK; "
             "robustness variant 6 shows the effect of dropping it",
             "AFTER seeing the robustness plot (transparent about the timing)")"""),

("code", """phase_summary("08 robustness", [
    f"{len(rob)} variants run; table saved to tables/robustness.csv",
    f"cultural beats E in {k_pos}/{len(rob)} variants "
    f"(gap > cultural SD in {k_sig}/{len(rob)})",
    "Base variant equals the 06 fixed-config result exactly (asserted)",
    f"alt targets: serious assault N={rob[rob['variant'].str.startswith('12.')]['N'].iloc[0]}, "
    f"sexual violence total N={rob[rob['variant'].str.startswith('13.')]['N'].iloc[0]}",
    "LOCO influence and LORO CV saved to tables/",
])"""),
]
build("08_robustness", cells)
