import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 04 — Merge UNODC × WVS
**Phase 4.** Inner join on ISO3, report N and the dropped countries on each side
(derived from the data), data-flow figure, save `data/processed/model_table.csv`,
`tables/merged_countries.csv` and `tables/dropped_countries.csv`. Expect N close
to the config expectation."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from vaw_pipeline import (E_FEATS, EXPECTED, FIG, INTERIM, PROCESSED, TAB,
                          check_soft, phase_summary, save_fig)

pd.set_option("display.width", 160)"""),

("md", """## 4.1 Load both interim tables and join (no duplicate iso column)"""),

("code", """unodc = pd.read_csv(INTERIM / "unodc_country.csv")
wvs = pd.read_csv(INTERIM / "wvs_country_features.csv")
print("UNODC countries:", len(unodc), "| WVS countries:", len(wvs))

merged = unodc.merge(wvs, left_on="Iso3_code", right_on="iso", how="inner")
merged = merged.drop(columns=["iso"])          # keep the UNODC copy only
merged = merged.rename(columns={"Iso3_code": "iso"})
assert not merged.columns.duplicated().any(), f"duplicate columns: {merged.columns[merged.columns.duplicated()]}"
print("MERGED N =", len(merged), "| duplicated column names: none")"""),

("md", """## 4.2 Who was dropped on each side (derived from the data)"""),

("code", """only_unodc = sorted(set(unodc["Iso3_code"]) - set(wvs["iso"]))
only_wvs = sorted(set(wvs["iso"]) - set(unodc["Iso3_code"]))
print(f"in UNODC but not WVS ({len(only_unodc)}):", only_unodc)
print(f"\\nin WVS but no rape rate ({len(only_wvs)}):", only_wvs)
print("\\nNOTE: the WVS-only countries are exactly those without a usable"
      " recorded rape rate - the sample skews away from the regions they sit in;"
      " stated as a limitation in docs/results_summary.md")

# which countries each side lost, for 09's limitations (never typed there)
dropped = pd.DataFrame(
    [{"side": side, "iso": iso} for side, isos in
     [("UNODC only (no WVS attitudes)", only_unodc),
      ("WVS only (no recorded rate)", only_wvs)] for iso in isos])
dropped.to_csv(TAB / "dropped_countries.csv", index=False)
print(f"saved tables/dropped_countries.csv ({len(dropped)} rows)")"""),

("md", """## 4.3 Data-flow figure (N filled in)"""),

("code", """fig, ax = plt.subplots(figsize=(9, 5))
ax.axis("off")
ax.set_xlim(0, 7); ax.set_ylim(0, 5)
def box(x, y, t, c="#e8f0fe"):
    ax.add_patch(plt.Rectangle((x, y), 2.2, 0.9, color=c, ec="#4878cf"))
    ax.text(x + 1.1, y + 0.45, t, ha="center", va="center", fontsize=9)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#555"))

box(0, 3.6, f"UNODC\\n{unodc['Iso3_code'].nunique()} countries\\nrape rate 2016-24")
box(0, 1.2, f"WVS Wave 7\\n{len(wvs)} countries\\nattitudes")
box(3.6, 2.4, f"MERGE (inner join on ISO3)\\nN = {len(merged)} countries", c="#fde8e8")
box(3.6, 0.3, f"model_table.csv\\nE | R | P | J features\\nlog1p(rape rate)", c="#eafbea")
arrow(2.2, 3.9, 3.6, 3.1); arrow(2.2, 1.9, 3.6, 2.7); arrow(4.7, 2.4, 4.7, 1.2)
ax.set_title(f"Data flow: UNODC + WVS -> {len(merged)} countries", fontsize=12)
fig.tight_layout()
save_fig(fig, "04_data_flow")"""),

("md", """## 4.4 Save model table + merged_countries summary"""),

("code", """merged.to_csv(PROCESSED / "model_table.csv", index=False)
print("saved data/processed/model_table.csv")
print(merged[["iso", "Country", "Region", "rape_rate", "log_rape_rate"]].head())"""),

("code", """missing_E = merged[E_FEATS].isna().apply(
    lambda row: ", ".join([c for c, v in zip(E_FEATS, row) if v]), axis=1)
mc = merged[["iso", "Country", "Region", "n_resp", "n_years"]].copy()
mc["missing_E_features"] = missing_E.replace("", "none")
mc.to_csv(TAB / "merged_countries.csv", index=False)
print("saved tables/merged_countries.csv")
n_gdp_missing = int(merged["log_gdp"].isna().sum())
n_gini_missing = int(merged["gini"].isna().sum())
print(f"merged countries missing log_gdp: {n_gdp_missing} "
      f"({merged.loc[merged['log_gdp'].isna(), 'iso'].tolist()})")
print(f"merged countries missing gini:    {n_gini_missing} "
      f"({merged.loc[merged['gini'].isna(), 'iso'].tolist()})")
mc.head(8)"""),

("md", """## 4.5 Acceptance"""),

("code", """check_soft(f"N close to {EXPECTED['merged_n']}",
           abs(len(merged) - EXPECTED["merged_n"]) <= 5, f"(got {len(merged)})")
check_soft("no 'iso.1' column", "iso.1" not in merged.columns)
check_soft("no duplicated column names", not merged.columns.duplicated().any())
phase_summary("04 merge", [
    f"N = {len(merged)} countries",
    f"Dropped: {len(only_unodc)} UNODC-only, {len(only_wvs)} WVS-only (listed above)",
    "Saved data/processed/model_table.csv and tables/merged_countries.csv",
])"""),
]
build("04_merge", cells)
