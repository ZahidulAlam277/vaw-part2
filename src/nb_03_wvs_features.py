import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 03 — Clean WVS and Engineer Features
**Phase 3.** Recode per `src/config.py::VARIABLE_SPEC` (directions verified
against the official codebook, `docs/WVS7_codebook_v6.pdf`). Higher = more
patriarchal / religious / trusting. Vectorized weighted country aggregation,
composite indices with Cronbach's alpha (+ alpha-if-item-dropped), Q32 flip
decided from the data and logged. Saves
`data/interim/wvs_country_features.csv`, `docs/feature_dictionary.md`,
`data/interim/feature_dictionary.csv`."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import numpy as np
import pandas as pd
from vaw_pipeline import (INDEX_ITEMS, INTERIM, ROOT, VARIABLE_SPEC,
                          alpha_if_dropped, cronbach_alpha, feature_name,
                          item_total_corr, load_wvs, log_decision,
                          phase_summary, recode_negatives, weighted_mean_df)

pd.set_option("display.width", 160)"""),

("md", """## 3.1 Load, recode missing codes, recode directions from VARIABLE_SPEC"""),

("code", """wvs = load_wvs()
wvs = recode_negatives(wvs)
print("rows:", len(wvs), "| countries:", wvs["B_COUNTRY_ALPHA"].nunique())

def apply_recode(rule, s):
    \"\"\"Recode one WVS variable per its VARIABLE_SPEC rule.\"\"\"
    if rule == "5-x-or-flip":
        rule = "5-x"          # direction decided below from item correlations
    if rule == "as-is":
        return s
    if rule == "religious-01":
        # 1 = religious person; NaN PRESERVED (no NaN->0)
        return s.eq(1).astype(float).where(s.notna())
    if rule.endswith("-x"):
        k = float(rule.split("-")[0])
        return k - s          # 5-x, 6-x, 8-x, 9-x
    raise ValueError(rule)

# Q32 flip decision: correlate the 5-x recode with the other P items
# (respondent level). If it loads NEGATIVELY, keep the raw direction instead.
p_others = [feature_name(v) for v in ["Q28", "Q29", "Q30", "Q31", "Q33"]]
tmp = pd.DataFrame({feature_name(v): apply_recode(VARIABLE_SPEC[v]["recode"],
                                                  wvs[v])
                    for v in VARIABLE_SPEC
                    if VARIABLE_SPEC[v]["recode"] != "exclude"
                    and v not in ("GDPpercap1", "giniWB")})
corr_5x = tmp["p_q32"].corr(tmp[p_others].mean(axis=1))
q32_rule = "5-x" if corr_5x >= 0 else "as-is"
print(f"Q32 recode 5-x vs mean of other P items: r = {corr_5x:.3f}"
      f" -> rule: {q32_rule}")
log_decision(f"Q32 direction: {'keep agree=patriarchal (5-x)' if q32_rule == '5-x' else 'flip to as-is (agree=less patriarchal)'}",
             f"correlation of the 5-x recode with the mean of Q28/Q29/Q30/Q31/Q33 is {corr_5x:.3f}"
             " (negative would mean the recode loads against the other P items)",
             "before seeing any model results (item-correlation check only)")

# build all recoded item columns from the spec
rec = {}
for var, spec in VARIABLE_SPEC.items():
    if spec["recode"] in ("exclude",):
        continue
    if var in ("GDPpercap1", "giniWB", "Q260"):
        continue                      # country-level / respondent meta, handled separately
    rule = q32_rule if var == "Q32" else spec["recode"]
    rec[feature_name(var)] = apply_recode(rule, wvs[var])
X = pd.DataFrame(rec)
X["B_COUNTRY_ALPHA"] = wvs["B_COUNTRY_ALPHA"].values
X["W_WEIGHT"] = wvs["W_WEIGHT"].values
X["A_YEAR"] = wvs["A_YEAR"].values
X["Q260"] = wvs["Q260"].values
X["GDPpercap1"] = wvs["GDPpercap1"].values
X["giniWB"] = wvs["giniWB"].values
print(X[list(rec)].describe().T[["mean", "std", "min", "max"]].round(3))"""),

("md", """## 3.2 Acceptance checks: no negative codes, means inside scale bounds, Q173 NaN preserved"""),

("code", """item_cols = list(rec)
assert not (X[item_cols] < 0).any().any(), "negative codes remain"
print("PASS - no negative codes in any item column")

bad = []
for var, spec in VARIABLE_SPEC.items():
    f = feature_name(var)
    if f not in X.columns or spec["recode"] in ("exclude",):
        continue
    lo, hi = spec["scale"]
    m = X[f].mean()
    if lo is not None and m < lo - 1e-9: bad.append((f, m, lo, hi))
    if hi is not None and m > hi + 1e-9: bad.append((f, m, lo, hi))
print("PASS - every item mean inside scale bounds" if not bad
      else f"FAIL - outside bounds: {bad}")

raw_missing_q173 = int(wvs["Q173"].isna().sum() + (wvs["Q173"] < 0).sum())
feat_missing_q173 = int(X["r_q173"].isna().sum())
print(f"Q173 raw missing: {raw_missing_q173} | r_q173 NaN: {feat_missing_q173}")
assert raw_missing_q173 == feat_missing_q173, "Q173 NaN count changed (NaN->0 bug)"
print("PASS - Q173 NaN preserved exactly")"""),

("md", """## 3.3 Vectorized weighted aggregation to country level"""),

("code", """agg = weighted_mean_df(X, item_cols, "B_COUNTRY_ALPHA", "W_WEIGHT")
agg["n_resp"] = X.groupby("B_COUNTRY_ALPHA").size()
agg["survey_year"] = X.groupby("B_COUNTRY_ALPHA")["A_YEAR"].median()
print("country-level item table:", agg.shape)
agg.head()"""),

("md", """## 3.4 Composite indices + Cronbach's alpha (item sets as used)"""),

("code", """print("Cronbach's alpha, respondent level (pooled), exact index item sets:")
alpha_pooled = {}
for name, items in INDEX_ITEMS.items():
    a = cronbach_alpha(X[items])
    alpha_pooled[name] = a
    print(f"  {name}: alpha = {a:.3f} (k={len(items)})")
    aid = alpha_if_dropped(X[items]).round(3)
    print("    alpha if item dropped:", aid.to_dict())
pd.DataFrame([alpha_pooled]).T.rename(columns={0: "alpha"}) \\
  .to_csv(INTERIM / "index_alphas.csv", index_label="index")

for name, items in INDEX_ITEMS.items():
    alphas = X.groupby("B_COUNTRY_ALPHA")[items].apply(cronbach_alpha)
    print(f"  mean within-country alpha {name}: {alphas.mean():.3f} "
          f"(computable for {alphas.notna().sum()} countries)")

# item-total correlations (pooled) for the pruning rule in 05
print("\\nitem-total correlations:")
itc_rows = []
for name, items in INDEX_ITEMS.items():
    itc = item_total_corr(X[items])
    print(f"  {name}: {itc.round(3).to_dict()}")
    for item, v in itc.items():
        itc_rows.append({"index": name, "item": item, "item_total_corr": v})
pd.DataFrame(itc_rows).to_csv(INTERIM / "item_total_corr.csv", index=False)"""),

("code", """# build indices: z-standardize each item ACROSS RESPONDENTS, take the weighted
# country mean, then average the country z-scores across items
resp_mean = X[item_cols].mean()
resp_std = X[item_cols].std()
for name, items in INDEX_ITEMS.items():
    Z = pd.DataFrame((X[items] - resp_mean[items]) / resp_std[items])
    Z["B_COUNTRY_ALPHA"] = X["B_COUNTRY_ALPHA"].values
    Z["W_WEIGHT"] = X["W_WEIGHT"].values
    zc = weighted_mean_df(Z, items, "B_COUNTRY_ALPHA", "W_WEIGHT")
    agg[name] = zc.mean(axis=1)

# economic group at country level (GDP is country-constant; 0 = missing)
gdp = X.groupby("B_COUNTRY_ALPHA")["GDPpercap1"].first()
agg["log_gdp"] = np.log(gdp.where(gdp > 0))
gini = X.groupby("B_COUNTRY_ALPHA")["giniWB"].first()
agg["gini"] = gini.where(gini > 0)
print(agg[["log_gdp", "gini", "religiosity_index", "patriarchy_index",
           "trust_index"]].describe().round(3))
print(f"valid log_gdp: {agg['log_gdp'].notna().sum()} of {len(agg)} countries")
print(f"valid gini:    {agg['gini'].notna().sum()} of {len(agg)} countries")"""),

("md", """## 3.5 Sensitivity: patriarchy index among men / women only"""),

("code", """p_items_idx = INDEX_ITEMS["patriarchy_index"]
for sex, lab in [(1, "male"), (2, "female")]:
    sub = X[X["Q260"] == sex]
    a = weighted_mean_df(sub, p_items_idx, "B_COUNTRY_ALPHA", "W_WEIGHT")
    z = (a - sub[p_items_idx].mean()) / sub[p_items_idx].std()
    agg[f"patriarchy_{lab}"] = z.mean(axis=1)
print(agg[["patriarchy_male", "patriarchy_female"]].describe().round(3))"""),

("md", """## 3.6 Save + feature dictionary built from VARIABLE_SPEC"""),

("code", """agg.index.name = "iso"
agg.to_csv(INTERIM / "wvs_country_features.csv")
print("saved data/interim/wvs_country_features.csv | countries:", len(agg))"""),

("code", """# feature dictionary generated from VARIABLE_SPEC (+ derived columns)
rows = []
for var, spec in VARIABLE_SPEC.items():
    if spec["recode"] == "exclude":
        rows.append(dict(feature=feature_name(var) if var != "Q174" else "(excluded)",
                         group=spec["group"], source=var, recode=spec["recode"],
                         scale=f"{spec['scale'][0]}-{spec['scale'][1]}",
                         direction=spec["direction"], label=spec["label"]))
        continue
    if var in ("GDPpercap1", "giniWB"):
        rows.append(dict(feature=feature_name(var), group=spec["group"],
                         source=var, recode=spec["recode"],
                         scale="country-level",
                         direction=spec["direction"], label=spec["label"]))
        continue
    rule = q32_rule if var == "Q32" else spec["recode"]
    rows.append(dict(feature=feature_name(var), group=spec["group"],
                     source=var, recode=rule,
                     scale=f"{spec['scale'][0]}-{spec['scale'][1]}",
                     direction=spec["direction"], label=spec["label"]))
for name, items in INDEX_ITEMS.items():
    rows.append(dict(feature=name,
                     group=name.split("_")[0][0].upper(),
                     source=" + ".join(items), recode="mean of country z-scores",
                     scale="z-composite", direction="higher = more of the construct",
                     label=name))
rows += [dict(feature="survey_year", group="meta", source="A_YEAR",
              recode="median per country", scale="year",
              direction="later = more recent survey", label="Survey year"),
         dict(feature="n_resp", group="meta", source="count",
              recode="respondents per country", scale="count",
              direction="n/a", label="Number of respondents")]
fd = pd.DataFrame(rows)
fd.to_csv(INTERIM / "feature_dictionary.csv", index=False)
lines = ["# Feature dictionary (generated from src/config.py::VARIABLE_SPEC)", "",
         "| feature | group | source | recode | scale | direction | label |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append("| " + " | ".join(str(r[k]) for k in
                  ["feature", "group", "source", "recode", "scale",
                   "direction", "label"]) + " |")
(ROOT / "docs" / "feature_dictionary.md").write_text("\\n".join(lines) + "\\n",
                                                    encoding="utf-8")
print("saved data/interim/feature_dictionary.csv and docs/feature_dictionary.md")
fd.head(8)"""),

("code", """phase_summary("03 WVS features", [
    f"Respondents: {len(X):,} | countries: {len(agg)}",
    f"Indices built: {list(INDEX_ITEMS)}",
    f"Q32 recode rule: {q32_rule} (decision logged in docs/decisions.md)",
    "Alphas, alpha-if-dropped and item-total correlations printed above",
    "Q174 excluded (orientation item); _pct agree columns dropped (unused)",
    "Acceptance checks in 3.2: negative codes / scale bounds / Q173 NaN",
])"""),
]
build("03_wvs_features", cells)
