import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 07 — Explainability (SHAP)
**Phase 9.** Final FIXED_RF pipeline fit on all data for EXPLANATION ONLY
(in-sample explanations). Beeswarm, bar, dependence plots (standardized axes),
waterfalls for highest / lowest / mid-range / largest-OOF-residual country,
group shares for the pruned AND full sets with bootstrap CIs, grouped
permutation importance, and a computed direction table. SHAP shows what the
model uses, NOT causes."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr
from vaw_pipeline import (FIXED_RF, N_BOOT_SHAP, N_PERM_GROUP, PROCESSED,
                          SEED, TAB, VARIABLE_SPEC, phase_summary, save_fig, clear_outputs, ordered_features)
from cv import make_model, oof_r2

np.random.seed(SEED)
clear_outputs("07")"""),

("md", """## 7.1 Load model config + features from json/tables (nothing typed here)"""),

("code", """df = pd.read_csv(PROCESSED / "model_table.csv")
fs = json.load(open(PROCESSED / "feature_set.json"))
best_cfg = json.load(open(TAB / "best_config.json"))
FEATS = ordered_features(fs, "pruned")
y = df["log_rape_rate"].values
X = df[FEATS].values.astype(float)
print("pruned features:", FEATS)
print("FIXED_RF:", FIXED_RF, "| from best_config.json:", best_cfg["fixed_rf"])
assert best_cfg["fixed_rf"] == FIXED_RF

final = make_model("rf", FIXED_RF)
final.fit(X, y)
Xt = pd.DataFrame(final[:-1].transform(X), columns=FEATS)
explainer = shap.TreeExplainer(final.named_steps["m"])
sv = explainer(Xt)

# assert additivity: base + sum(SHAP) == prediction for every country
pred_model = final.predict(X)
pred_shap = sv.base_values + sv.values.sum(axis=1)
assert np.allclose(pred_model, pred_shap, atol=1e-6), \\
    f"SHAP additivity failed: max diff {np.abs(pred_model - pred_shap).max()}"
print(f"SHAP additivity OK (max |diff| = {np.abs(pred_model - pred_shap).max():.2e})")
print("NOTE: these are IN-SAMPLE explanations of the final fit.")"""),

("md", """## 7.2 Global: beeswarm + bar (standardized feature values)"""),

("code", """fig = plt.figure(figsize=(9, 6))
shap.plots.beeswarm(sv, max_display=16, show=False)
plt.title("SHAP beeswarm - what the model uses (not causes);\\n"
          "feature values standardized by the pipeline")
save_fig(plt.gcf(), "07_shap_beeswarm")"""),

("code", """fig = plt.figure(figsize=(8, 5))
shap.plots.bar(sv, max_display=16, show=False)
plt.title("Mean |SHAP| (standardized scale)")
save_fig(plt.gcf(), "07_shap_bar")"""),

("md", """## 7.3 Dependence plots for the top features (x-axis: standardized value)"""),

("code", """top = abs(sv.values).mean(axis=0).argsort()[::-1][:5]
for j in top:
    fig = plt.figure(figsize=(6, 4))
    shap.plots.scatter(sv[:, j], color=sv, show=False)
    plt.title(f"SHAP dependence: {FEATS[j]} (standardized)")
    plt.xlabel(f"{FEATS[j]} (standardized)")
    save_fig(plt.gcf(), f"07_shap_dep_{FEATS[j]}")"""),

("md", """## 7.4 Waterfalls: highest, lowest, mid-range, largest OOF-residual country"""),

("code", """oof_tab = pd.read_csv(TAB / "oof_predictions.csv")
best_model = best_cfg["model"]
i_max = int(df["log_rape_rate"].idxmax())
i_min = int(df["log_rape_rate"].idxmin())
i_mid = int((df["log_rape_rate"] - df["log_rape_rate"].median()).abs().idxmin())
big_res = (oof_tab.assign(ar=oof_tab["residual_best"].abs())
           .sort_values("ar", ascending=False).iloc[0])
i_res = int(df.index[df["iso"] == big_res["iso"]][0])
examples = [("highest rate", i_max), ("lowest rate", i_min),
            ("mid-range", i_mid),
            (f"largest OOF residual ({big_res['iso']}, "
             f"resid={big_res['residual_best']:.2f})", i_res)]
for lab, i in examples:
    fig = plt.figure(figsize=(8, 5))
    shap.plots.waterfall(sv[i], max_display=10, show=False)
    plt.title(f"{df.loc[i, 'iso']} - {lab}\\n(in-sample explanation)")
    save_fig(plt.gcf(), f"07_waterfall_{df.loc[i, 'iso']}")"""),

("md", """## 7.5 Group shares E / R / P / J: pruned AND full sets, bootstrap CIs"""),

("code", """def group_shares(feats_list, model):
    \"\"\"mean |SHAP| share per group (%) - sums to 100 by construction.\"\"\"
    Xx = df[feats_list].values.astype(float)
    svx = shap.TreeExplainer(model.named_steps["m"])(
        pd.DataFrame(model[:-1].transform(Xx), columns=feats_list))
    gm = {c: fs["groups"].get(c, "?") for c in feats_list}
    s = pd.Series(abs(svx.values).mean(axis=0), index=feats_list) \\
        .groupby(gm).sum()
    return s / s.sum() * 100

final_full = make_model("rf", FIXED_RF).fit(df[fs["full"]].values.astype(float), y)

rng = np.random.default_rng(SEED)
def boot_shares(feats_list, n_boot=N_BOOT_SHAP):
    Xb_full = df[feats_list].values.astype(float)
    out = []
    for b in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        m = make_model("rf", FIXED_RF)
        m.fit(Xb_full[idx], y[idx])
        svb = shap.TreeExplainer(m.named_steps["m"])(
            pd.DataFrame(m[:-1].transform(Xb_full[idx]), columns=feats_list))
        gm = {c: fs["groups"].get(c, "?") for c in feats_list}
        s = pd.Series(abs(svb.values).mean(axis=0), index=feats_list) \\
            .groupby(gm).sum()
        out.append((s / s.sum() * 100).reindex(sorted(set(gm.values())))
                   .fillna(0))
    return pd.DataFrame(out)

share_rows = []
boot_store = {}
for set_name, feats_list, mdl in [("pruned", FEATS, final),
                                  ("full", fs["full"], final_full)]:
    sh = group_shares(feats_list, mdl)
    assert abs(sh.sum() - 100) < 1e-6, "group shares must sum to 100"
    bt = boot_shares(feats_list)
    boot_store[set_name] = bt
    for g in bt.columns:
        share_rows.append({
            "set": set_name, "group": g, "share_pct": round(sh.get(g, 0), 1),
            "ci_low": round(np.percentile(bt[g], 2.5), 1),
            "ci_high": round(np.percentile(bt[g], 97.5), 1)})
    print(set_name, "shares:", sh.round(1).to_dict())
shares = pd.DataFrame(share_rows)
shares.to_csv(TAB / "shap_group_shares.csv", index=False)
print("saved tables/shap_group_shares.csv")
print("\\nNOTE: the full set contains near-duplicate items, which can inflate"
      " the P share relative to the pruned set - that contrast is the point"
      " of showing both.")"""),

("code", """fig, ax = plt.subplots(figsize=(7.5, 4.5))
sets_in = sorted(shares["set"].unique())
width = 0.8 / len(sets_in)
for k, sn in enumerate(sets_in):
    sub = shares[shares["set"] == sn]
    xs = np.arange(len(sub)) + (k - (len(sets_in) - 1) / 2) * width
    ax.bar(xs, sub["share_pct"], width=width, label=sn,
           yerr=[sub["share_pct"] - sub["ci_low"], sub["ci_high"] - sub["share_pct"]],
           capsize=3)
ax.set_xticks(np.arange(shares["group"].nunique()))
ax.set_xticklabels(sorted(shares["group"].unique()))
ax.set_xlabel("feature group"); ax.set_ylabel("share of mean |SHAP| (%)")
ax.set_title(f"Group shares with {N_BOOT_SHAP}-bootstrap 95% CI")
ax.legend()
save_fig(fig, "07_shap_group_shares")"""),

("md", """## 7.6 Grouped permutation importance (whole group permuted, 20 repeats)"""),

("code", """# correlated features split SHAP credit -> permute each GROUP's columns together;
# delta OOF R2 on one fixed shuffled 5-fold (seed 42)
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
base_r2 = oof_r2("rf", X, y, FIXED_RF)["r2"][0]
print(f"baseline OOF R2 (fixed 5-fold) = {base_r2:.3f}")
perm_rows = []
rng2 = np.random.default_rng(SEED)
for g in ["E", "R", "P", "J"]:
    # check if group has any features in FEATS
    if g not in set(fs["groups"].values()): continue
    cols = [i for i, c in enumerate(FEATS) if fs["groups"][c] == g]
    r2s = []
    for _ in range(N_PERM_GROUP):
        Xp = X.copy()
        for i in cols:
            Xp[:, i] = rng2.permutation(Xp[:, i])
        oofp = np.empty_like(y)
        for tr, te in kf.split(Xp):
            m = make_model("rf", FIXED_RF)
            m.fit(Xp[tr], y[tr])
            oofp[te] = m.predict(Xp[te])
        r2s.append(r2_score(y, oofp))
    d = base_r2 - np.mean(r2s)
    perm_rows.append({"group": g, "delta_R2": round(d, 3),
                      "sd": round(np.std(r2s), 3)})
    print(f"  permute {g}: dR2 = {d:.3f} +/- {np.std(r2s):.3f}")
pd.DataFrame(perm_rows).to_csv(TAB / "shap_grouped_permutation.csv", index=False)"""),

("md", """## 7.7 Direction table: Spearman(feature value, SHAP value)"""),

("code", """dir_rows = []
for j, c in enumerate(FEATS):
    m = ~np.isnan(X[:, j])
    r = spearmanr(X[m, j], sv.values[m, j])
    dir_rows.append({"feature": c, "group": fs["groups"][c],
                     "spearman_value_vs_shap": round(r.statistic, 3),
                     "p": round(r.pvalue, 4),
                     "effect": "higher feature -> higher predicted log rate"
                     if r.statistic > 0 else
                     "higher feature -> lower predicted log rate"})
directions = pd.DataFrame(dir_rows)
directions.to_csv(TAB / "shap_direction.csv", index=False)
print("saved tables/shap_direction.csv")
print(directions.to_string(index=False))

p_dir = directions[directions["feature"] == "patriarchy_index"]
if len(p_dir):
    s = p_dir["spearman_value_vs_shap"].iloc[0]
    print(f"\\nComputed direction of the P composite: {s:.3f} -> "
          f"{'MORE' if s > 0 else 'LESS'} patriarchal norms associated with "
          f"{'HIGHER' if s > 0 else 'LOWER'} recorded rates in this model."
          " If negative, this is consistent with reporting/recording bias"
          " (more patriarchal countries record fewer rapes), NOT necessarily"
          " less violence.")"""),

("code", """phase_summary("07 SHAP", [
    "Beeswarm, bar, dependence, waterfalls saved to figures/",
    f"Group shares (pruned): "
    f"{shares[shares['set'] == 'pruned'][['group', 'share_pct']].to_dict('records')}",
    f"Bootstrap CIs (n={N_BOOT_SHAP}) and grouped permutation saved to tables/",
    f"Direction table: {len(directions)} features, computed signs only",
])"""),
]
build("07_shap", cells)
