import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 06 — Modeling and the Hypothesis Test
**Phases 7-8.** Part A: model comparison — Dummy, RidgeCV, ElasticNetCV,
Region-only ridge, and TRUE nested-CV-tuned RF and XGB (tuning only inside
outer-train folds) — with KNNImputer -> Scaler -> model fitted only inside CV.
Metric: 50 repeats of shuffled 5-fold, pooled OOF R2 per repeat (mean, SD,
2.5-97.5 pct), plus log-scale RMSE/MAE and back-transformed MAE/median abs error.
Part B: the hypothesis test — feature sets on identical folds with FIXED_RF —
paired country-bootstrap CIs, permutation test (1000 y-shuffles), LOOCV
cross-check. Target: log1p(rape rate). Seed 42 everywhere."""),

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
from vaw_pipeline import (FIXED_RF, N_BOOT_COUNTRY, N_PERMUTATIONS,
                          N_REPEATS, N_REPEATS_NESTED, PROCESSED, RF_GRID,
                          SEED, TAB, XGB_GRID, phase_summary, save_fig)
from cv import (leave_one_region_out, loocv_r2, make_model, nested_cv,
                oof_r2, paired_country_bootstrap, repeated_oof_r2)

sns.set_theme(style="whitegrid")
np.random.seed(SEED)"""),

("md", """## 6.1 Data and feature sets (loaded from feature_set.json - no typed lists)"""),

("code", """df = pd.read_csv(PROCESSED / "model_table.csv")
fs = json.load(open(PROCESSED / "feature_set.json"))
GROUPS = {}
for f, g in fs["groups"].items():
    if f in fs["pruned"]:
        GROUPS.setdefault(g, []).append(f)
for g in GROUPS: GROUPS[g].sort()
FEATS = [c for g in ["E", "R", "P", "J"] if g in GROUPS for c in GROUPS[g]]
assert sorted(FEATS) == sorted(fs["pruned"]), \\
    "feature list must come from feature_set.json"

df = pd.concat([df, pd.get_dummies(df["Region"], prefix="reg", drop_first=True)],
               axis=1)
REG = [c for c in df.columns if c.startswith("reg_")]
y = df["log_rape_rate"].values
print("N countries:", len(df), "| pruned features:", len(FEATS))
for g, cols in GROUPS.items(): print(" ", g, cols)
print("region dummies:", REG)"""),

("md", """## 6.2 Model comparison (tuned models use true nested CV)"""),

("code", """def summarize(kind, res, label=None, params=None):
    \"\"\"Row for the comparison table from a repeated-CV result dict.\"\"\"
    r2, oof = res["r2"], res["oof"]
    # nested_cv returns only r2/oof - derive rmse/mae from pooled OOF
    rmse = res.get("rmse", np.array([np.sqrt(((y - oof) ** 2).mean())]))
    mae = res.get("mae", np.array([np.abs(y - oof).mean()]))
    ybt, obt = np.expm1(y), np.expm1(oof)
    return {
        "model": label or kind,
        "R2_mean": round(r2.mean(), 3), "R2_sd": round(r2.std(), 3),
        "R2_p2.5": round(np.percentile(r2, 2.5), 3),
        "R2_p97.5": round(np.percentile(r2, 97.5), 3),
        "RMSE_log": round(rmse.mean(), 3), "MAE_log": round(mae.mean(), 3),
        "MAE_bt": round(np.abs(ybt - obt).mean(), 1),
        "MedAE_bt": round(np.median(np.abs(ybt - obt)), 1),
        "n_repeats": len(r2), "params": json.dumps(params or {}),
    }

rows, oofs = [], {}
for kind, label, params, res in [
    ("dummy", "dummy_mean", None, repeated_oof_r2("dummy", df[FEATS].values, y)),
    ("ridge", "ridge_cv", None, repeated_oof_r2("ridge", df[FEATS].values, y)),
    ("enet", "elasticnet_cv", None, repeated_oof_r2("enet", df[FEATS].values, y)),
    ("ridge", "region_only_ridge", None,
     repeated_oof_r2("ridge", df[REG].values, y)),
]:
    oofs[label] = res["oof"]
    rows.append(summarize(kind, res, label, params))
    print(rows[-1]["model"], "R2 =", rows[-1]["R2_mean"], "+/-", rows[-1]["R2_sd"])

# back-transformed RMSE note: dominated by GBR (max rate ~96), so we report
# back-transformed MAE / median abs error instead - computed above
print("\\nNOTE: back-transformed RMSE is dominated by GBR (the single largest"
      " recorded rate); MAE_bt / MedAE_bt are the reported back-transformed"
      " metrics.")"""),

("code", """# true nested CV for RF and XGB: inner 3-fold GridSearchCV on outer-train only
nested = {}
for kind, grid in [("rf", RF_GRID), ("xgb", XGB_GRID)]:
    res = nested_cv(kind, df[FEATS].values, y, grid,
                    n_repeats=N_REPEATS_NESTED)
    nested[kind] = res
    oofs[f"{kind}_nested"] = res["oof"]
    rows.append(summarize(kind, res, f"{kind}_nested"))
    print(f"{kind}_nested R2 = {res['r2'].mean():.3f} +/- {res['r2'].std():.3f}")

cp = pd.DataFrame([{"model": k, **p} for k, res in nested.items()
                   for p in res["params"]])
cp.to_csv(TAB / "chosen_params.csv", index=False)
print("saved tables/chosen_params.csv (", len(cp), "outer folds )")
print("most frequent chosen RF params:", cp[cp.model == 'rf']
      .drop(columns='model').mode().iloc[0].to_dict())

cmp = pd.DataFrame(rows)
cmp.to_csv(TAB / "model_comparison.csv", index=False)
print("saved tables/model_comparison.csv")"""),

("code", """fig, ax = plt.subplots(figsize=(9, 4.5))
colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(cmp)))
ax.bar(cmp["model"], cmp["R2_mean"], yerr=cmp["R2_sd"], capsize=4, color=colors)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("out-of-fold R2 (log scale)")
ax.set_title(f"Model comparison ({N_REPEATS} repeats; nested models: "
             f"{N_REPEATS_NESTED} repeats)")
plt.xticks(rotation=20, ha="right")
save_fig(fig, "06_model_comparison")"""),

("md", """## 6.3 Out-of-fold predicted vs actual + residuals (best model)"""),

("code", """best = cmp.loc[cmp["R2_mean"].idxmax(), "model"]
print("best family:", best)
oof_best = oofs[best]
resid = y - oof_best
oof_df = df[["iso", "Country"]].copy()
oof_df["y_actual"] = y
for k, v in oofs.items(): oof_df[f"oof_{k}"] = v
oof_df["residual_best"] = y - oof_best
oof_df.to_csv(TAB / "oof_predictions.csv", index=False)
print("saved tables/oof_predictions.csv")

top_res = oof_df.reindex(oof_df["residual_best"].abs()
                         .sort_values(ascending=False).index).head(5)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y, oof_best, s=30, color="#4878cf")
for _, r in oof_df.iterrows():
    axes[0].annotate(r["iso"], (r["y_actual"], r[f"oof_{best}"]),
                     fontsize=6, alpha=0.6)
lims = [min(y.min(), oof_best.min()), max(y.max(), oof_best.max())]
axes[0].plot(lims, lims, "k--", lw=1)
axes[0].set_xlabel("actual log1p(rate)"); axes[0].set_ylabel("out-of-fold prediction")
axes[0].set_title(f"Predicted vs actual ({best})")
axes[1].scatter(oof_best, resid, s=30, color="#d65f5f", alpha=0.7)
for _, r in top_res.iterrows():
    axes[1].annotate(r["iso"], (r[f"oof_{best}"], r["residual_best"]), fontsize=8)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xlabel("prediction"); axes[1].set_ylabel("residual")
axes[1].set_title("Residuals (5 largest labelled)")
save_fig(fig, "06_pred_vs_actual")
print("5 largest-residual countries:",
      top_res[["iso", "residual_best"]].to_dict("records"))"""),

("md", """## 6.4 THE HYPOTHESIS TEST: feature sets on identical folds, FIXED_RF (no per-subset tuning)"""),

("code", """sets = {
    "E": GROUPS["E"], "R": GROUPS["R"], "P": GROUPS["P"], "J": GROUPS["J"],
    "cultural": GROUPS["R"] + GROUPS["P"] + GROUPS["J"],
    "combined": FEATS,
    "E+Region": GROUPS["E"] + REG,
    "Region-only": REG,
    "cultural+Region": GROUPS["R"] + GROUPS["P"] + GROUPS["J"] + REG,
}
res_hyp = {name: repeated_oof_r2("rf", df[cols].values, y, FIXED_RF)
           for name, cols in sets.items()}
hyp_rows = []
for name, res in res_hyp.items():
    hyp_rows.append({
        "set": name, "n_features": len(sets[name]),
        "R2_mean": round(res["r2"].mean(), 3),
        "R2_sd": round(res["r2"].std(), 3),
        "R2_p2.5": round(np.percentile(res["r2"], 2.5), 3),
        "R2_p97.5": round(np.percentile(res["r2"], 97.5), 3),
        "n_repeats": len(res["r2"]),
    })
    print(f"{name:16s} R2 = {res['r2'].mean():.3f} +/- {res['r2'].std():.3f}")
hyp = pd.DataFrame(hyp_rows)

# paired country-bootstrap CIs for the differences + fraction of repeats won
deltas = [("cultural", "E"), ("combined", "E"), ("combined", "cultural"),
          ("E+Region", "Region-only")]
d_rows = []
for a, b in deltas:
    pt, lo, hi = paired_country_bootstrap(res_hyp[a]["oof"], res_hyp[b]["oof"],
                                          y, N_BOOT_COUNTRY)
    frac = float((res_hyp[a]["r2"] > res_hyp[b]["r2"]).mean())
    d_rows.append({"delta": f"{a} - {b}", "delta_R2": round(pt, 3),
                   "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                   "frac_repeats_first_beats": frac})
    print(f"{a} - {b}: dR2 = {pt:.3f} [{lo:.3f}, {hi:.3f}] "
          f"| first better in {frac:.0%} of repeats")
dd = pd.DataFrame(d_rows)
hyp_out = pd.concat([hyp, pd.DataFrame({"set": [f"DELTA {d['delta']}"
                                         for _, d in dd.iterrows()],
                                        "R2_mean": dd["delta_R2"],
                                        "R2_sd": np.nan,
                                        "R2_p2.5": dd["ci_low"],
                                        "R2_p97.5": dd["ci_high"],
                                        "n_features": np.nan,
                                        "n_repeats": N_BOOT_COUNTRY})],
                    ignore_index=True)
hyp_out.to_csv(TAB / "hypothesis_feature_sets.csv", index=False)
print("saved tables/hypothesis_feature_sets.csv")"""),

("code", """names = [n for n in sets if n != "Region-only"]
means = [res_hyp[n]["r2"].mean() for n in names]
sds = [res_hyp[n]["r2"].std() for n in names]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(names, means, yerr=sds, capsize=4,
       color=plt.get_cmap("tab10")(np.linspace(0, 1, len(names))))
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("out-of-fold R2"); ax.set_title("Economic vs cultural vs combined (FIXED_RF)")
plt.xticks(rotation=20, ha="right")
save_fig(fig, "06_hypothesis_test")

sign_ce = res_hyp["cultural"]["r2"].mean() - res_hyp["E"]["r2"].mean()
print(f"\\ncultural - E: {sign_ce:+.3f} (this tests whether cultural variables add"
      " predictive information beyond economic ones; it does NOT prove"
      " causation and it does not prove the reporting-bias mechanism)")"""),

("md", """## 6.5 LOOCV cross-check (normal LeaveOneOut import)"""),

("code", """loo_r2 = loocv_r2("rf", df[FEATS].values, y, FIXED_RF)
print(f"LOOCV R2 (fixed RF, combined) = {loo_r2:.3f} "
      f"(50-repeat CV said {res_hyp['combined']['r2'].mean():.3f})")"""),

("md", """## 6.6 Permutation test: 1000 y-shuffles, FIXED_RF, same fixed folds"""),

("code", """# one fixed shuffled 5-fold partition (seed 42), parallel over permutations
obs = oof_r2("rf", df[FEATS].values, y, FIXED_RF)["r2"][0]
rng = np.random.default_rng(SEED)
perms = [rng.permutation(y) for _ in range(N_PERMUTATIONS)]
Xall = df[FEATS].values

def perm_r2(perm):
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score as _r2
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty_like(perm)
    for tr, te in kf.split(Xall):
        m = make_model("rf", FIXED_RF)
        m.fit(Xall[tr], perm[tr])
        oof[te] = m.predict(Xall[te])
    return _r2(perm, oof)

null_r2 = np.array(Parallel(n_jobs=-1)(delayed(perm_r2)(p) for p in perms))
k = int((null_r2 >= obs).sum())
p_perm = (k + 1) / (N_PERMUTATIONS + 1)
print(f"observed R2 = {obs:.3f} | null mean = {null_r2.mean():.3f}, "
      f"null 95th pct = {np.percentile(null_r2, 95):.3f} | "
      f"p = ({k}+1)/({N_PERMUTATIONS}+1) = {p_perm:.4f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(null_r2, bins=30, color="#bbb")
ax.axvline(obs, color="#d65f5f", lw=2)
ax.set_title(f"Null R2 distribution, {N_PERMUTATIONS} permutations (p={p_perm:.4f})")
save_fig(fig, "06_permutation_test")"""),

("md", """## 6.7 Leave-one-region-out CV (GroupKFold by Region)"""),

("code", """loro = leave_one_region_out(df["Region"].values,
                            {"E": sets["E"], "cultural": sets["cultural"],
                             "combined": FEATS, "Region-only": REG},
                            df, y, kind="rf", params=FIXED_RF)
print(loro.round(3))"""),

("md", """## 6.8 Save best config"""),

("code", """modal_rf = cp[cp.model == "rf"].drop(columns="model").mode().iloc[0].to_dict()
best_config = {
    "model": best, "feature_set": "pruned",
    "features": FEATS, "fixed_rf": FIXED_RF,
    "modal_nested_rf_params": {k: (v.item() if hasattr(v, "item") else v)
                               for k, v in modal_rf.items()},
    "seed": SEED, "n_repeats": N_REPEATS,
    "repeated_fixed_rf_combined_R2_mean": round(res_hyp["combined"]["r2"].mean(), 6),
    "permutation_p": p_perm, "loocv_R2_fixed_rf": round(loo_r2, 4),
}
json.dump(best_config, open(TAB / "best_config.json", "w"), indent=1)
print("saved tables/best_config.json")
phase_summary("06 modeling", [
    f"Best family: {best} (R2 {cmp['R2_mean'].max():.3f}); dummy baseline R2 "
    f"{cmp.loc[cmp['model'] == 'dummy_mean', 'R2_mean'].iloc[0]:.3f}",
    f"cultural - E: {sign_ce:+.3f}; permutation p = {p_perm:.4f}",
    "Tables saved: model_comparison, chosen_params, hypothesis_feature_sets,",
    "oof_predictions, best_config",
])"""),
]
build("06_modeling", cells)
