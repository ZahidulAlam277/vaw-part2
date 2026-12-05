"""Single source of truth for every constant in the VAW capstone (Part 2).
Notebooks import from here; no numbers/lists/years/hyperparameters live in notebooks.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
DOCS = ROOT / "docs"
for _d in (DATA, RAW, INTERIM, PROCESSED, FIG, TAB, DOCS):
    _d.mkdir(parents=True, exist_ok=True)

UNODC_XLSX = RAW / "data_cts_violent_and_sexual_crime.xlsx"
WVS_CSV = RAW / "WVS_Cross-National_Wave_7_csv_v6_0.csv"

# ---------------------------------------------------------------- seeds / repeats
SEED = 42
N_REPEATS = 50          # repeats of shuffled 5-fold for reported CV scores
N_REPEATS_NESTED = 10   # outer repeats for true nested CV

# ---------------------------------------------------------------- windows / codes
WINDOW_MAIN = (2016, 2024)
WINDOW_ALT = (2017, 2022)
UK_MAP = {"GBR_E_W": "GBR", "GBR_NI": "NIR"}
EXCLUDE_CODES = ["GBR_S", "IRQ_C"]   # residual sub-UK rows / Iraq region row

# ---------------------------------------------------------------- target definition
TARGET = {
    "Indicator": "Violent offences",
    "Category": "Sexual violence: Rape",
    "Sex": "Total",
    "Unit of measurement": "Rate per 100,000 population",
}

# alternative targets for robustness (checked dynamically; overlap printed)
ALT_TARGETS = {
    "serious_assault": {
        "Indicator": "Violent offences",
        "Category": "Serious assault",
        "Sex": "Total",
        "Unit of measurement": "Rate per 100,000 population",
    },
    "sexual_violence_total": {
        "Indicator": "Violent offences",
        "Category": "Sexual violence",
        "Sex": "Total",
        "Unit of measurement": "Rate per 100,000 population",
    },
}

# ---------------------------------------------------------------- soft expectations
# used ONLY for warnings in 01/04 - never asserted
EXPECTED = {
    "unodc_rows": 34974,
    "unodc_countries": 159,
    "unodc_years": (2003, 2024),
    "merged_n": 51,
}

# ---------------------------------------------------------------- model config
# fixed RF for all hypothesis-test subsets and all robustness variants
FIXED_RF = {"n_estimators": 500, "max_depth": 3, "min_samples_leaf": 3,
            "max_features": 0.5}

# tuning grids for true nested CV (tuning happens only inside outer-train folds)
RF_GRID = {"m__max_depth": [2, 3, 4], "m__min_samples_leaf": [3, 5]}
XGB_GRID = {"m__max_depth": [2, 3], "m__learning_rate": [0.05, 0.2],
            "m__n_estimators": [200], "m__subsample": [0.8, 1.0],
            "m__reg_lambda": [1.0, 5.0]}
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 300.0]
ENET_ALPHAS = [0.001, 0.01, 0.1, 1.0]

# ---------------------------------------------------------------- bootstrap sizes
N_PERMUTATIONS = 1000    # y-shuffle permutation test
N_BOOT_SHAP = 200        # bootstrap refits for SHAP group-share CIs
N_BOOT_COUNTRY = 2000    # paired country bootstrap for delta R2 CIs
N_PERM_GROUP = 20        # repeats of grouped permutation importance
N_REPEATS_LOCO = 10      # repeats per dropped country in leave-one-country-out

# ---------------------------------------------------------------- analysis thresholds
MISS_MAX_FRAC = 0.30     # drop features missing in > this fraction of countries
PRUNE_RHO = 0.85         # |Spearman| above which features are clustered for pruning
VIF_MAX = 10.0           # iterative pruning stops below this VIF
ALPHA_MIN = 0.7          # min Cronbach alpha for a composite to represent its cluster

# ---------------------------------------------------------------- WVS variables
# Every WVS variable used anywhere: group, recode rule, scale bounds, direction
# note, label. Feature name derived as f"{group[0].lower()}_{var.lower()}" except
# the two economic country-level vars which map to fixed names.
VARIABLE_SPEC = {
    # P - patriarchal gender norms
    "Q28":  dict(group="P", recode="5-x", scale=(1, 4),
                 direction="agree = patriarchal (reversed)",
                 label="When a mother works for pay, the children suffer"),
    "Q29":  dict(group="P", recode="5-x", scale=(1, 4),
                 direction="agree = patriarchal (reversed)",
                 label="Men make better political leaders than women"),
    "Q30":  dict(group="P", recode="5-x", scale=(1, 4),
                 direction="agree = patriarchal (reversed)",
                 label="University more important for a boy than a girl"),
    "Q31":  dict(group="P", recode="5-x", scale=(1, 4),
                 direction="agree = patriarchal (reversed)",
                 label="Men make better business executives than women"),
    "Q32":  dict(group="P", recode="5-x-or-flip", scale=(1, 4),
                 direction="agree = traditional; flip decided from item-total corr (03)",
                 label="Being a housewife is just as fulfilling as working for pay"),
    "Q33":  dict(group="P", recode="6-x", scale=(1, 5),
                 direction="agree = patriarchal (reversed)",
                 label="When jobs are scarce, men have more right to a job"),
    "Q189": dict(group="P", recode="as-is", scale=(1, 10),
                 direction="higher = wife-beating more justifiable",
                 label="Justifiable: man beating his wife"),
    # R - religiosity
    "Q164": dict(group="R", recode="as-is", scale=(1, 10),
                 direction="higher = more religious",
                 label="Importance of God in your life"),
    "Q171": dict(group="R", recode="8-x", scale=(1, 7),
                 direction="higher = more frequent attendance (reversed)",
                 label="Attendance at religious services"),
    "Q172": dict(group="R", recode="9-x", scale=(1, 8),
                 direction="higher = more frequent prayer (reversed)",
                 label="How often do you pray"),
    "Q173": dict(group="R", recode="religious-01", scale=(0, 1),
                 direction="1 = religious person (NaN preserved for missing)",
                 label="Self-described religious person"),
    "Q174": dict(group="R", recode="exclude", scale=(1, 2),
                 direction="orientation item, not religiosity strength",
                 label="Meaning of religion (EXCLUDED)"),
    # J - institutional trust
    "Q69":  dict(group="J", recode="5-x", scale=(1, 4),
                 direction="higher = more trust (reversed)",
                 label="Confidence: the police"),
    "Q70":  dict(group="J", recode="5-x", scale=(1, 4),
                 direction="higher = more trust (reversed)",
                 label="Confidence: the courts"),
    "Q71":  dict(group="J", recode="5-x", scale=(1, 4),
                 direction="higher = more trust (reversed)",
                 label="Confidence: the government"),
    # E - economic (respondent-level)
    "Q50":  dict(group="E", recode="as-is", scale=(1, 10),
                 direction="higher = more satisfied",
                 label="Satisfaction with financial situation"),
    "Q287": dict(group="E", recode="6-x", scale=(1, 5),
                 direction="higher = higher subjective class (reversed)",
                 label="Subjective social class"),
    "Q288": dict(group="E", recode="as-is", scale=(1, 10),
                 direction="higher = higher income decile",
                 label="Income decile"),
    # E - country-level, built into WVS file
    "GDPpercap1": dict(group="E", recode="log", scale=(0, None),
                       direction="higher = richer; 0 = missing -> NaN",
                       label="GDP per capita PPP (World Bank 2019) -> log_gdp"),
    "giniWB": dict(group="E", recode="as-is", scale=(0, 100),
                   direction="higher = more unequal; 0 = missing -> NaN",
                   label="GINI index (World Bank) -> gini"),
    # V - violence acceptance (sensitivity only, never in main model)
    "Q190": dict(group="V", recode="as-is", scale=(1, 10),
                 direction="higher = more acceptable",
                 label="Justifiable: parents beating children"),
    "Q191": dict(group="V", recode="as-is", scale=(1, 10),
                 direction="higher = more acceptable",
                 label="Justifiable: violence against other people"),
    # meta
    "Q260": dict(group="meta", recode="as-is", scale=(1, 2),
                 direction="1=male 2=female (sensitivity only)",
                 label="Sex of respondent"),
}

# WVS columns loaded from the 190 MB csv (usecols)
WVS_COLS = (["B_COUNTRY_ALPHA", "W_WEIGHT", "A_YEAR"]
            + [v for v in VARIABLE_SPEC if v not in ("GDPpercap1", "giniWB")]
            + ["GDPpercap1", "giniWB"])

# items included in each composite index (indices built in 03)
INDEX_ITEMS = {
    "religiosity_index": ["r_q164", "r_q171", "r_q172", "r_q173"],
    "patriarchy_index": ["p_q28", "p_q29", "p_q30", "p_q31", "p_q32", "p_q33", "p_q189"],
    "trust_index": ["j_q69", "j_q70"],
    "violence_index": ["v_q190", "v_q191"],
}

# ---------------------------------------------------------------- derived groups
def feature_name(var: str) -> str:
    """WVS variable -> feature column name used everywhere downstream."""
    if var == "GDPpercap1":
        return "log_gdp"
    if var == "giniWB":
        return "gini"
    g = VARIABLE_SPEC[var]["group"][0].lower()
    return f"{g}_{var.lower()}"


def groups_from_spec() -> dict:
    """Groups derived from VARIABLE_SPEC (single source; no string patterns)."""
    out = {}
    for var, spec in VARIABLE_SPEC.items():
        if spec["recode"] == "exclude" or spec["group"] in ("meta",):
            continue
        out.setdefault(spec["group"], []).append(feature_name(var))
    return {g: sorted(c) for g, c in out.items()}


# ---------------------------------------------------------------- feature lists
IDX_COLS = list(INDEX_ITEMS) + ["log_gdp", "gini"]   # indices + the 2 economic
E_FEATS = groups_from_spec()["E"]                    # economic group features
