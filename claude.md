# Project CLAUDE.md

## 1. Project Overview
AI-Driven Predictive Modeling of Violence Against Women — Part 2
Tests whether non-economic variables explain variance in country-level police-recorded sexual-violence rates beyond economic variables. N ≈ 51 countries. Correlational, not causal.

## 2. Key Files
- `tools/audit_outputs.py` — output audit script (uses MANIFEST)
- `MANIFEST` — single source of truth for expected output files (figures/, tables/, data/)
- `src/vaw_pipeline.py` — shared helpers including `clear_outputs(prefix)`
- `notebooks/01_audit.ipynb` through `notebooks/09_report.ipynb` — pipeline steps

## 3. Src Layout
```
src/
  vaw_pipeline.py   # shared helpers, loaders, recoding, CV utilities
  build_nb.py       # notebook generator
  nb_*.py           # per-notebook generators
  config.py         # constants, paths, VARIABLE_SPEC
  cv.py             # cross-validation machinery
  plots.py          # plotting utilities
```

## 4. Run Order
`01_audit` → `02_clean_unodc` → `03_wvs_features` → `04_merge` → `05_eda` → `06_modeling` → `07_shap` → `08_robustness` → `09_report`

## 5. Key Label
Target: police-recorded rape rate (both sexes) — NOT female-only, NOT true prevalence.

## 6. Figure/Table Management
- MANIFEST defines expected patterns (wildcards allowed)
- `audit_outputs.py --warn` flags files in MANIFEST not referenced in code
- `clear_outputs(prefix)` called at start of notebooks 02, 04, 05, 06, 07, 08
- Stale dynamic-loop outputs (07_shap_dep_*, 07_waterfall_*) moved to archive/

## 7. Audit Rules (tools/audit_outputs.py)
- Orphan = file not matching any MANIFEST pattern
- Reference scan = WARNING only (--warn flag)
- Count checks: warn if >5 files match `figures/07_shap_dep_*.png` or >4 match `figures/07_waterfall_*.png`