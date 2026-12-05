import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from build_nb import build

cells = [
("md", """# 01 — Load and Audit
**Phase 1.** Load UNODC crime data and WVS Wave 7, print shapes/dtypes/years/
countries/nulls, and soft-check the expectations in `src/config.py` (PASS /
WARNING, never asserted). Seed 42 set in `src/vaw_pipeline.py`."""),

("code", """import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (p / "src").exists():
        sys.path.append(str(p / "src")); break
import numpy as np
import pandas as pd
from vaw_pipeline import (EXPECTED, ROOT, check_soft, load_unodc, load_wvs,
                          phase_summary)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)"""),

("md", """## 1.1 UNODC — load and basic shape"""),

("code", """unodc = load_unodc()
print("shape:", unodc.shape)
print(unodc.dtypes)
unodc.head(3)"""),

("code", """print("countries:", unodc["Iso3_code"].nunique())
print("years:", unodc["Year"].min(), "-", unodc["Year"].max())
print("rows:", len(unodc))
print("\\nnulls per column:")
print(unodc.isna().sum())
print("\\nduplicate full rows:", unodc.duplicated().sum())"""),

("md", """## 1.2 UNODC — soft checks against config.EXPECTED"""),

("code", """check_soft(f"{EXPECTED['unodc_rows']:,} rows",
           len(unodc) == EXPECTED["unodc_rows"], f"(got {len(unodc)})")
check_soft(f"{EXPECTED['unodc_countries']} countries",
           unodc["Iso3_code"].nunique() == EXPECTED["unodc_countries"],
           f"(got {unodc['Iso3_code'].nunique()})")
check_soft(f"years {EXPECTED['unodc_years'][0]}-{EXPECTED['unodc_years'][1]}",
           (unodc["Year"].min(), unodc["Year"].max()) == EXPECTED["unodc_years"],
           f"(got {unodc['Year'].min()}-{unodc['Year'].max()})")
check_soft("only 2 units",
           set(unodc["Unit of measurement"].dropna().unique()) ==
           {"Counts", "Rate per 100,000 population"})
check_soft("3 indicators",
           set(unodc["Indicator"].dropna().unique()) ==
           {"Violent offences", "Victims of serious assault",
            "Victims of sexual violence"})
check_soft("no female homicide indicator",
           not unodc["Indicator"].str.contains("homicide", case=False, na=False).any())

# female-only rows: how many countries have them?
fem = unodc[(unodc["Sex"] == "Female") &
            (unodc["Unit of measurement"] == "Rate per 100,000 population")]
print("female-only rate rows:", len(fem), "| countries:", fem["Iso3_code"].nunique())"""),

("md", """## 1.3 UNODC — the primary target filter (from config.TARGET)"""),

("code", """from vaw_pipeline import TARGET, target_filter

tgt = target_filter(unodc)
print("primary target rows:", len(tgt), "| countries:", tgt["Iso3_code"].nunique())
print("year range:", tgt["Year"].min(), "-", tgt["Year"].max())
print("filter spec:", TARGET)
tgt.head()"""),

("md", """## 1.4 WVS Wave 7 — load only needed columns and audit"""),

("code", """wvs = load_wvs()
print("shape:", wvs.shape)
print("countries (B_COUNTRY_ALPHA):", wvs["B_COUNTRY_ALPHA"].nunique())
print("survey years (A_YEAR):", wvs["A_YEAR"].min(), "-", wvs["A_YEAR"].max())
print("weights: min", wvs["W_WEIGHT"].min(), "max", wvs["W_WEIGHT"].max(),
      "| any <=0:", (wvs["W_WEIGHT"] <= 0).any())
print("\\nnulls per column:")
print(wvs.isna().sum())
print("\\nduplicate respondent rows (all cols):", wvs.duplicated().sum())"""),

("code", """# negative codes -1..-5 = missing; count them per column
qcols = [c for c in wvs.columns if c.startswith("Q")]
neg = (wvs[qcols] < 0).sum().sort_values(ascending=False)
print("negative-code counts (missing indicators):")
print(neg[neg > 0])"""),

("code", """# respondents per country
n_per = wvs.groupby("B_COUNTRY_ALPHA").size().sort_values()
print("respondents per country: min", n_per.min(), "max", n_per.max())
print("smallest 3:", dict(n_per.head(3)))
n_gdp = int((wvs.groupby("B_COUNTRY_ALPHA")["GDPpercap1"].first() > 0).sum())
n_gini = int((wvs.groupby("B_COUNTRY_ALPHA")["giniWB"].first() > 0).sum())
print(f"GDPpercap1 valid countries (>0): {n_gdp} of {wvs['B_COUNTRY_ALPHA'].nunique()}")
print(f"giniWB valid countries (>0):    {n_gini} of {wvs['B_COUNTRY_ALPHA'].nunique()}")"""),

("md", """## 1.5 What we have vs what is missing (derived from the data)"""),

("code", """tgt_cats = set(unodc["Category"].dropna().unique())
have_missing = pd.DataFrame([
    ("Target: police-recorded rape rate (both sexes)", "HAVE"
     if "Sexual violence: Rape" in tgt_cats else "MISSING",
     "UNODC Violent offences / Sexual violence: Rape, Rate, Total"),
    ("Target: serious assault rate (alt target)", "HAVE"
     if "Serious assault" in tgt_cats else "MISSING",
     "UNODC Violent offences / Serious assault, Rate, Total"),
    ("Target: sexual violence, all perpetrators (alt)", "HAVE"
     if "Sexual violence" in tgt_cats else "MISSING",
     "UNODC Violent offences / Sexual violence, Rate, Total"),
    ("Target: total IPV rate", "MISSING", "no such indicator in UNODC file"),
    ("Target: female homicide", "MISSING",
     "no such indicator in UNODC file"),
    ("Economic: GDP per capita", "HAVE" if n_gdp > 0 else "MISSING",
     f"WVS built-in GDPpercap1, {n_gdp} countries"),
    ("Economic: inequality (Gini)", "HAVE" if n_gini > 0 else "MISSING",
     f"WVS built-in giniWB, {n_gini} countries"),
    ("Economic: unemployment", "MISSING", "not in either file"),
    ("WVS attitudes", "HAVE",
     f"{wvs.shape[0]} respondents, {wvs['B_COUNTRY_ALPHA'].nunique()} countries"),
    ("WVS codebook", "HAVE", "docs/WVS7_codebook_v6.pdf (directions verified)"),
], columns=["Item", "Status", "Detail"])
have_missing"""),

("code", """phase_summary("01 audit", [
    f"UNODC: {unodc.shape[0]} rows, {unodc['Iso3_code'].nunique()} countries, "
    f"{unodc['Year'].min()}-{unodc['Year'].max()}",
    f"Primary target rows: {len(tgt)}, countries: {tgt['Iso3_code'].nunique()}",
    f"WVS: {wvs.shape[0]} respondents, {wvs['B_COUNTRY_ALPHA'].nunique()} countries",
    "All soft checks printed above - see PASS/WARNING lines",
    "Next: 02_clean_unodc.ipynb",
])"""),
]
build("01_audit", cells)
