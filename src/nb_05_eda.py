import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 05 — EDA: missing data, distributions, outliers, collinearity, feature pruning
**Phases 5-6.** Missingness and the >30% rule, distributions, all-feature
Spearman ranking vs log Y (top 6 plotted), region boxplots with n annotations,
computed outlier flags + leave-one-country-out influence, then the
pre-declared collinearity pruning rule (clusters at |rho|>0.85, VIF<10).
Writes `tables/feature_pruning.csv` and `data/processed/feature_set.json`
(full + pruned sets)."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor
from vaw_pipeline import (ALPHA_MIN, FIXED_RF, IDX_COLS, INDEX_ITEMS, INTERIM,
                          MISS_MAX_FRAC, N_REPEATS_LOCO, PROCESSED, PRUNE_RHO,
                          TAB, VIF_MAX, VARIABLE_SPEC, feature_name,
                          groups_from_spec, log_decision, phase_summary,
                          save_fig,
                          clear_outputs)
clear_outputs("05")
from cv import leave_one_country_out, oof_r2

pd.set_option("display.width", 180)
sns.set_theme(style="whitegrid")"""),

("md", """## Part A — 5.1 Missingness and the >30% drop rule"""),

("code", """df = pd.read_csv(PROCESSED / "model_table.csv")
META = ["iso", "Country", "Region", "Subregion", "rape_rate", "rape_rate_sd",
        "n_years", "log_rape_rate", "flag_zero", "n_resp", "survey_year"]
feats = [c for c in df.columns if c not in META]
print("features:", len(feats))

# modeling candidates: E/R/P/J raw items + the 3 main composite indices
# (V group = violence acceptance, patriarchy_male/female = sensitivity only)
groups_spec = groups_from_spec()
cand = [c for g in ("E", "R", "P", "J") for c in groups_spec[g]
        if c in df.columns]
cand += [c for c in ("religiosity_index", "patriarchy_index", "trust_index")
         if c in df.columns]
print("candidates:", len(cand))

miss = df[feats].isna().mean().sort_values(ascending=False)
print("\\nmissingness per feature (fraction of countries):")
print(miss[miss > 0].round(2))"""),

("code", """fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df[feats].isna(), cbar=False, cmap="Greys", ax=ax)
ax.set_title("Missingness: countries x features")
ax.set_yticks([]); ax.set_ylabel("countries (rows)")
save_fig(fig, "05_missingness_heatmap")"""),

("code", """# decision rule (threshold in config): drop features missing above MISS_MAX_FRAC
drop_feats = miss[miss > MISS_MAX_FRAC].index.tolist()
print(f"DROPPED (>{MISS_MAX_FRAC:.0%} missing):", drop_feats)
feats = [c for c in feats if c not in drop_feats]
df = df.drop(columns=drop_feats)

# flag countries missing a whole group
for g, cols in groups_spec.items():
    ok = [c for c in cols if c in df.columns]
    bad = df[df[ok].isna().all(axis=1)]["iso"].tolist()
    if bad:
        print(f"countries missing whole {g} group: {bad}")
# NOTE: no imputation here - KNNImputer sits inside the CV pipeline"""),

("md", """## 5.2 Missing Gini / log_gdp: how many countries, which"""),

("code", """for c in ["log_gdp", "gini"]:
    if c in df.columns:
        who = df.loc[df[c].isna(), ["iso", "Country"]]
        print(f"{c}: missing in {len(who)} of {len(df)} countries -> {who['iso'].tolist()}")
    else:
        print(f"{c}: DROPPED by the >30% rule")"""),

("md", """## Part B — 5.3 Distributions"""),

("code", """fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df["rape_rate"], bins=20, color="#4878cf", edgecolor="white")
axes[0].set_title(f"Y raw (n={len(df)})")
axes[1].hist(df["log_rape_rate"], bins=20, color="#ee854a", edgecolor="white")
axes[1].set_title("Y = log1p(rate) (modeling target)")
save_fig(fig, "05_y_distribution")"""),

("code", """idx_cols = [c for c in IDX_COLS if c in df.columns]
df[idx_cols].hist(figsize=(11, 7), bins=12, edgecolor="white")
plt.suptitle("Feature-group distributions")
plt.tight_layout()
save_fig(plt.gcf(), "05_feature_distributions")"""),

("code", """df[["log_rape_rate"] + idx_cols].describe().round(2)"""),

("md", """## 5.4 Scatter: ALL candidate features ranked by |Spearman| vs log Y, top 6 shown"""),

("code", """# all modeling candidates (E/R/P/J items + indices), ranked by |Spearman|
# rho vs log Y. Saved: 09 reads the P rows from here for the direction wording.
cands = [c for c in cand if c in df.columns]
FD = pd.read_csv(INTERIM / "feature_dictionary.csv").set_index("feature")["group"]
rows = []
for c in cands:
    r = spearmanr(df[c], df["log_rape_rate"], nan_policy="omit")
    rows.append({"feature": c, "group": FD.get(c, "?"),
                 "rho": r.statistic, "p": r.pvalue})
spearman_y = pd.DataFrame(rows).sort_values("rho", key=abs, ascending=False)
print("Spearman rho with log Y (all candidates, ranked by |rho|):")
print(spearman_y.round(4).to_string(index=False))
spearman_y.to_csv(TAB / "spearman_vs_y.csv", index=False)
print("saved tables/spearman_vs_y.csv")

top = spearman_y.set_index("feature")["rho"]
top6 = top.index[:6]
print("top 6 by |rho|:", list(top6))
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, c in zip(axes.ravel(), top6):
    m = df[[c, "log_rape_rate", "iso"]].dropna()
    ax.scatter(m[c], m["log_rape_rate"], s=28, color="#4878cf", alpha=0.75)
    for _, r in m.iterrows():
        ax.annotate(r["iso"], (r[c], r["log_rape_rate"]), fontsize=6, alpha=0.6)
    z = np.polyfit(m[c], m["log_rape_rate"], 1)
    xs = np.linspace(m[c].min(), m[c].max(), 10)
    ax.plot(xs, np.polyval(z, xs), color="#d65f5f", lw=1.5)
    ax.set_title(f"{c}  (rho={top[c]:.2f})", fontsize=10)
    ax.set_xlabel(c); ax.set_ylabel("log1p(rape rate)")
fig.tight_layout()
save_fig(fig, "05_scatter_top_features")"""),

("md", """## 5.5 Boxplots by region (n annotated; regions with n<3 merged into Other)"""),

("code", """counts = df["Region"].value_counts()
small = counts[counts < 3].index.tolist()
df["Region_p"] = df["Region"].where(~df["Region"].isin(small), "Other")
print("region counts (after merging n<3 into Other):")
print(df["Region_p"].value_counts())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col in zip(axes, ["log_rape_rate", "patriarchy_index"]):
    order = sorted(df["Region_p"].unique())   # pandas boxplot axis = alphabetical
    df.boxplot(column=col, by="Region_p", ax=ax, rot=45)
    for i, reg in enumerate(order, start=1):
        n = (df["Region_p"] == reg).sum()
        ax.text(i, ax.get_ylim()[0], f"n={n}", ha="center", va="bottom",
                fontsize=8, color="#555")
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("By region"); plt.tight_layout()
save_fig(fig, "05_boxplots_region")"""),

("md", """## 5.6 Outliers: computed IQR / |z|>3 flags + leave-one-country-out influence"""),

("code", """y = df["log_rape_rate"]
q1, q3 = y.quantile([0.25, 0.75]); iqr = q3 - q1
iqr_out = df[(y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)].copy()
z_out = df[(y - y.mean()).abs() > 3 * y.std()].copy()
out_rows = pd.concat([iqr_out.assign(flag="IQR"), z_out.assign(flag="|z|>3")]) \\
    .drop_duplicates(subset="iso")
detail = out_rows[["iso", "flag", "rape_rate", "Region", "n_resp"]].copy()
detail["missing_features"] = out_rows[feats].isna().apply(
    lambda row: ", ".join([c for c, v in zip(feats, row) if v]) or "none", axis=1)
print(f"IQR outliers on log Y: {iqr_out['iso'].tolist()}")
print(f"|z|>3 outliers on log Y: {z_out['iso'].tolist()}")
print("\\nflagged countries (kept; sensitivity re-runs drop them):")
print(detail.to_string(index=False))
print("\\nfeature-wise |z|>3:")
for c in [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]:
    z = (df[c] - df[c].mean()) / df[c].std()
    o = df[z.abs() > 3]["iso"].tolist()
    if o: print(f"  {c}: {o}")"""),

("code", """# main outlier evidence: leave-one-country-out influence with FIXED_RF
# (single shuffled 5-fold, seed 42, full raw-item set)
analysis_feats = [c for c in cand if not c.endswith("_index")]
Xa = df[analysis_feats].values.astype(float)
ya = df["log_rape_rate"].values
r2_full = oof_r2("rf", Xa, ya, FIXED_RF)["r2"][0]
r2_drop = leave_one_country_out("rf", Xa, ya, FIXED_RF)
infl = pd.DataFrame({"iso": df["iso"], "R2_without": r2_drop,
                     "delta_R2": r2_drop - r2_full}
                    ).sort_values("delta_R2", key=abs, ascending=False)
print(f"OOF R2 (all {len(df)} countries): {r2_full:.3f}")
print("\\nmost influential countries (drop-one, |delta R2| ranked):")
print(infl.head(8).round(4).to_string(index=False))
infl.to_csv(TAB / "loc_influence_eda.csv", index=False)"""),

("md", """## 5.7 Collinearity: feature-feature Spearman + VIF, then the pre-declared pruning rule"""),

("code", """# candidate modeling features (defined in 5.1: E/R/P/J items + main indices;
# V group and patriarchy_male/female are sensitivity-only and excluded)
corr_cols = cand
cm = df[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm, cmap="RdBu_r", center=0, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.7})
ax.set_title("Spearman correlations (features only - never Y)")
save_fig(fig, "05_correlation_heatmap")
assert "patriarchy_index" in cm.columns, "heatmap must contain patriarchy_index"

pairs = [(a, b, cm.loc[a, b]) for a in corr_cols for b in corr_cols
         if a < b and abs(cm.loc[a, b]) > PRUNE_RHO]
print(f"pairs with |rho|>{PRUNE_RHO}: {len(pairs)}")
for a, b, v in pairs: print(f"  {a} - {b}: {v:.3f}")"""),

("code", """# VIF on an imputed-for-EDA-ONLY copy (model imputation stays inside CV),
# with an intercept column as VIF reference. NOTE: candidates include the
# composite indices, which are near-exact averages of their items -> the
# all-candidates VIFs are degenerate; the kept-set VIFs below are the real ones.
import warnings
warnings.filterwarnings("ignore", message=".*poorly conditioned.*")
warnings.filterwarnings("ignore", message=".*rank-deficient.*")
Xi = df[corr_cols].copy()
Xi = Xi.fillna(Xi.median())  # NOTE: EDA-only copy for VIF/stability, not modeling
Xi = (Xi - Xi.mean()) / Xi.std()
Xi["const"] = 1.0
vif = pd.Series([variance_inflation_factor(Xi.values, i)
                 for i in range(Xi.shape[1] - 1)], index=corr_cols)
print("VIF (EDA copy only, all candidates):")
print(vif.sort_values(ascending=False).round(1))"""),

("code", """# ---- PRE-DECLARED PRUNING RULE (see docs/decisions.md; thresholds in config) ----
# 1) hierarchical clustering (complete linkage) of 1-|rho| at |rho|>PRUNE_RHO;
# 2) per cluster: keep the composite index if its pooled alpha >= ALPHA_MIN,
#    else the raw item with the highest item-total correlation;
#    p_q189 is ALWAYS kept as a separate P feature;
# 3) then iteratively drop the highest-VIF feature until all VIF < VIF_MAX.
dist = 1 - cm.abs().values
np.fill_diagonal(dist, 0)
from scipy.spatial.distance import squareform
link = linkage(squareform(dist, checks=False), method="complete")
clusters = fcluster(link, t=1 - PRUNE_RHO, criterion="distance")
cl = pd.DataFrame({"feature": corr_cols, "cluster": clusters})

alphas = pd.read_csv(INTERIM / "index_alphas.csv").set_index("index")["alpha"]
itc = pd.read_csv(INTERIM / "item_total_corr.csv")
itc_map = itc.set_index("item")["item_total_corr"].to_dict()

prune_log = []
kept = []
for cid, grp in cl.groupby("cluster"):
    members = grp["feature"].tolist()
    if len(members) == 1:
        kept.append(members[0]); continue
    rep = None
    for m in [m for m in members if m.endswith("_index")]:
        if pd.notna(alphas.get(m, np.nan)) and alphas[m] >= ALPHA_MIN:
            rep = m; break
    if rep is None:
        items = [m for m in members if m in itc_map]
        rep = max(items, key=lambda m: itc_map[m]) if items else sorted(members)[0]
    kept.append(rep)
    for m in members:
        if m != rep and m != "p_q189":
            prune_log.append({"feature": m, "cluster": int(cid),
                              "action": "dropped_cluster",
                              "reason": f"cluster {cid} at |rho|>0.85; kept {rep}",
                              "cluster_members": "; ".join(members)})
    if "p_q189" in members and rep != "p_q189":
        kept.append("p_q189")
        prune_log.append({"feature": "p_q189", "cluster": int(cid),
                          "action": "kept_extra",
                          "reason": "pre-declared: kept as separate P feature",
                          "cluster_members": "; ".join(members)})
kept = sorted(set(kept))
print("kept after clustering:", kept)"""),

("code", """# VIF iteration on the kept set (EDA copy, intercept included)
def vif_of(cols):
    Xi = df[cols].copy()
    Xi = Xi.fillna(Xi.median())
    Xi = (Xi - Xi.mean()) / Xi.std()
    Xi["const"] = 1.0
    return pd.Series([variance_inflation_factor(Xi.values, i)
                      for i in range(len(cols))], index=cols)

cols = list(kept)
EXEMPT_VIF = {"p_q189"}   # pre-declared: Q189 always kept as a separate P feature
while True:
    v = vif_of(cols)
    v_sel = v.drop(index=[c for c in EXEMPT_VIF if c in v.index])
    if v_sel.max() < 10 or len(cols) <= 2:
        break
    worst = v_sel.idxmax()
    cols.remove(worst)
    prune_log.append({"feature": worst, "cluster": np.nan,
                      "action": "dropped_vif",
                      "reason": f"VIF={v.max():.1f} >= 10 (iterative rule)",
                      "cluster_members": ""})
    print(f"dropped {worst}: VIF={v.max():.1f}")
pruned = cols
vif_final = vif_of(pruned)
print("\\nfinal pruned set:", pruned)
print("max VIF (all pruned):", round(vif_final.max(), 2),
      "| max VIF excluding exempt p_q189:",
      round(vif_final.drop(index=[c for c in EXEMPT_VIF
                                 if c in vif_final.index]).max(), 2))
res_pairs = [(a, b, df[pruned].corr(method='spearman').loc[a, b])
             for a in pruned for b in pruned if a < b and
             abs(df[pruned].corr(method='spearman').loc[a, b]) > 0.85]
print("residual pairs |rho|>0.85 in pruned set:", res_pairs)"""),

("code", """# persist the pruning decisions and the two feature sets
# full = ALL raw items (no composites, no male/female, no V group)
# pruned = pre-declared rule outcome (may contain composite indices)
groups_map = {f: g for g, cols_ in groups_spec.items() for f in cols_}
groups_map.update({"religiosity_index": "R", "patriarchy_index": "P",
                   "trust_index": "J"})
full = sorted([c for c in feats if c in groups_map
               and groups_map[c] in ("E", "R", "P", "J")
               and not c.endswith("_index")])
pruned_set = sorted([c for c in cand if c in pruned])

actions = {p["feature"]: p for p in prune_log}
def _cluster_of(f):
    if f in actions and pd.notna(actions[f]["cluster"]):
        return int(actions[f]["cluster"])
    m = cl.loc[cl["feature"] == f, "cluster"]
    return int(m.iloc[0]) if len(m) else -1
pp = pd.DataFrame([{
    "feature": f,
    "cluster": _cluster_of(f),
    "in_full": f in full, "in_pruned": f in pruned_set,
    "action": actions[f]["action"] if f in actions else
              ("kept" if f in pruned_set else "not_candidate"),
    "reason": actions[f]["reason"] if f in actions else "",
} for f in cand])
pp.to_csv(TAB / "feature_pruning.csv", index=False)

json.dump({"full": full, "pruned": pruned_set,
           "groups": {f: groups_map.get(f, "E")
                      for f in sorted(set(full) | set(pruned_set))},
           "prune_log": prune_log,
           "alphas": {k: float(v) for k, v in alphas.items()}},
          open(PROCESSED / "feature_set.json", "w"), indent=1)
print("saved tables/feature_pruning.csv and data/processed/feature_set.json")
print(f"full: {len(full)} features | pruned: {len(pruned_set)} features")
print("pruned set by group:")
for f in pruned_set:
    print(f"  {groups_map.get(f, '?'):>1} {f}")"""),

("md", """## 5.8 Reporting-bias proxy: Y vs police trust"""),

("code", """r = spearmanr(df["j_q69"], df["log_rape_rate"], nan_policy="omit")
print(f"Spearman(j_q69 police trust, log Y) = {r.statistic:.3f}, p = {r.pvalue:.4f}")
print("If strongly negative: low-trust countries may UNDER-record, biasing rates down."
      " Discussed as limitation; police trust stays in J group for now.")"""),

("code", """phase_summary("05 EDA", [
    f"Features after >30% rule: {len(feats)} (dropped: {drop_feats})",
    f"Full set: {len(full)} | pruned set: {len(pruned_set)} (max VIF "
    f"{vif_final.max():.1f})",
    f"Outliers kept: {out_rows['iso'].tolist()} (LOCO influence saved)",
    "Pruning decisions saved to tables/feature_pruning.csv",
    "Next: 06_modeling.ipynb loads data/processed/feature_set.json",
])"""),
]
build("05_eda", cells)
