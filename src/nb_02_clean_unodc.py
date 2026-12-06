import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 02 — Clean UNODC (target Y)
**Phase 2.** Apply the config target filter, fix UK codes, restrict to the
primary window, check duplicates/zeros/coverage, collapse to one row per country
(mean over years after averaging multi-source country-years), save
`data/interim/unodc_country.csv`. Figures: rate histograms, top/bottom-10 bars."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from vaw_pipeline import (EXCLUDE_CODES, INTERIM, UK_MAP, WINDOW_MAIN,
                          load_unodc, phase_summary, save_fig, target_filter,
                          clear_outputs)
clear_outputs("02")

pd.set_option("display.width", 160)"""),

("md", """## 2.1 Apply the primary-target filter"""),

("code", """unodc = load_unodc()
tgt = target_filter(unodc)
print("target rows:", len(tgt), "| countries:", tgt["Iso3_code"].nunique())"""),

("md", """## 2.2 UK code mapping and exclusions (from config)"""),

("code", """print("UK-ish codes before:", sorted(c for c in tgt["Iso3_code"].unique()
                                    if c.startswith("GB")))
tgt["Iso3_code"] = tgt["Iso3_code"].replace(UK_MAP)
tgt = tgt[~tgt["Iso3_code"].isin(EXCLUDE_CODES)]
print("after mapping, countries:", tgt["Iso3_code"].nunique())
print("GBR + NIR present:", {"GBR", "NIR"} <= set(tgt["Iso3_code"].unique()))
assert not tgt["Iso3_code"].str.contains("_").any(), "negative/sub codes remain\""""),

("md", """## 2.3 Restrict to the primary window"""),

("code", """tgt = tgt[(tgt["Year"] >= WINDOW_MAIN[0]) & (tgt["Year"] <= WINDOW_MAIN[1])].copy()
print("rows after window:", len(tgt), "| countries:", tgt["Iso3_code"].nunique())
print("years per country:")
print(tgt.groupby("Iso3_code")["Year"].nunique().describe())"""),

("md", """## 2.4 Duplicates per country-year and zeros"""),

("code", """# multiple sources can report the same country-year -> count them
dup = tgt.groupby(["Iso3_code", "Year"]).size()
print("country-year rows: max", dup.max(), "| country-years with >1 row:", (dup > 1).sum())
print(" -> collapsed to their MEAN below (documented decision)")

z = tgt[tgt["VALUE"] == 0]
print("\\nzero-rate rows:", len(z))
print(z[["Iso3_code", "Country", "Year", "VALUE", "Source"]])
print("\\nDecision: zeros flagged with flag_zero=True, kept (0 may be true or"
      " 'none recorded'); the robustness notebook re-checks dynamically whether"
      " any zero-rate country survives the merge.")"""),

("md", """## 2.5 Collapse to one row per country"""),

("code", """# country-year mean first (handles multi-source), then country-level summary
cy = tgt.groupby(["Iso3_code", "Country", "Region", "Subregion", "Year"],
                 as_index=False)["VALUE"].mean()

country = cy.groupby(["Iso3_code", "Country", "Region", "Subregion"],
                     as_index=False).agg(
    rape_rate=("VALUE", "mean"),
    rape_rate_sd=("VALUE", "std"),
    n_years=("VALUE", "count"),
)
country["log_rape_rate"] = np.log1p(country["rape_rate"])
country["flag_zero"] = country["rape_rate"] == 0
assert not country["Iso3_code"].duplicated().any(), "duplicate country after collapse"
print("countries:", len(country))
country.sort_values("rape_rate", ascending=False).head(10)"""),

("md", """## 2.6 Source column check"""),

("code", """src_counts = tgt.groupby("Iso3_code")["Source"].nunique()
print("countries with >1 source:", (src_counts > 1).sum(), "of", len(src_counts))
print("most common sources:")
print(tgt["Source"].value_counts().head(5))"""),

("md", """## 2.7 Figures"""),

("code", """fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(country["rape_rate"], bins=25, color="#4878cf", edgecolor="white")
axes[0].set_title(f"Police-recorded rape rate (n={len(country)})")
axes[0].set_xlabel(f"Rate per 100,000 (mean over {WINDOW_MAIN[0]}-{WINDOW_MAIN[1]})")
axes[1].hist(country["log_rape_rate"], bins=25, color="#ee854a", edgecolor="white")
axes[1].set_title("log1p(rate) - modeling target")
axes[1].set_xlabel("log1p(rate)")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_fig(fig, "02_target_distribution")"""),

("code", """top10 = country.nlargest(10, "rape_rate")
bot10 = country.nsmallest(10, "rape_rate").iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=False)
axes[0].barh(top10["Iso3_code"], top10["rape_rate"], color="#d65f5f")
axes[0].set_title("Top 10 rape rates")
axes[1].barh(bot10["Iso3_code"], bot10["rape_rate"], color="#6acc64")
axes[1].set_title("Bottom 10 rape rates")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save_fig(fig, "02_top_bottom10")"""),

("md", """## 2.8 Save and summarise"""),

("code", """country.to_csv(INTERIM / "unodc_country.csv", index=False)
print("saved data/interim/unodc_country.csv")
phase_summary("02 clean UNODC", [
    f"Countries: {len(country)} ({WINDOW_MAIN[0]}-{WINDOW_MAIN[1]} window)",
    f"Rate: min {country['rape_rate'].min():.2f}, median {country['rape_rate'].median():.2f}, "
    f"max {country['rape_rate'].max():.2f} ({country.loc[country['rape_rate'].idxmax(), 'Iso3_code']})",
    f"Zeros: {int(country['flag_zero'].sum())} countries flagged, kept",
    "Right-skewed -> log1p(rate) is the modeling target",
])"""),
]
build("02_clean_unodc", cells)
