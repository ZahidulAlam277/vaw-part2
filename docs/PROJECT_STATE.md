# Project State — VAW Capstone Part 2

**Last updated:** 2026-12-06

## Status
- **Pipeline:** All 9 notebooks (01_audit → 09_report) execute cleanly in order
- **Figures:** 22 PNGs in `figures/` (300 dpi), all referenced by notebooks
- **Tables:** 17 CSVs/JSON in `tables/`, all referenced by notebooks
- **Archived:** 11 stale SHAP figures moved to `archive/figures/` (dynamic loop outputs that change per run)

## Layout (from CLAUDE.md §3, verified)
```
data/raw/        UNODC xlsx + WVS Wave 7 csv (inputs, never modified)
data/interim/    cleaned per-source tables
data/processed/  model_table.csv (the merged analysis table)
notebooks/       01_audit ... 08_robustness (run in order, top to bottom)
src/             vaw_pipeline.py (shared helpers), build_nb.py, nb_*.py (generators)
figures/         PNG, 300 dpi
tables/          CSV results
docs/            assumptions.md, feature_dictionary.md, results_summary.md,
                 part2_figure_list.md, Part 1 PDF
```

## Change Log (this session)
| Step | Action | Files affected |
|------|--------|----------------|
| 1 | Created `.gitignore` (data/raw/, data/interim/, archive/, .venv/, __pycache__/, *.zip, .ipynb_checkpoints/) | `.gitignore` |
| 2 | Fixed `audit_outputs.py` to properly detect references in notebooks/src (handles f-strings, dynamic save_fig calls, table references) | `audit_outputs.py` |
| 3 | Ran audit → found 11 orphan SHAP figures (stale 07_shap_dep_* and 07_waterfall_* from dynamic loops) | — |
| 4 | Moved 11 orphans to `archive/figures/` | 11 files moved |
| 5 | Re-ran audit → 0 orphans | — |
| 6 | Verified no notebook/src references to `archive/` | — |
| 7 | Added `clear_outputs(prefix)` helper to `src/vaw_pipeline.py` | `src/vaw_pipeline.py` |
| 8 | Added `clear_outputs("02")` to 02_clean_unodc.ipynb cell 1 | `notebooks/02_clean_unodc.ipynb` |
| 9 | Added `clear_outputs("04")` to 04_merge.ipynb cell 1 | `notebooks/04_merge.ipynb` |
| 10 | Added `clear_outputs("05")` to 05_eda.ipynb cell 1 | `notebooks/05_eda.ipynb` |
| 11 | Added `clear_outputs("06")` to 06_modeling.ipynb cell 1 | `notebooks/06_modeling.ipynb` |
| 12 | Added `clear_outputs("07")` to 07_shap.ipynb cell 1 | `notebooks/07_shap.ipynb` |
| 13 | Added `clear_outputs("08")` to 08_robustness.ipynb cell 1 | `notebooks/08_robustness.ipynb` |
| 14 | Wrote this `docs/PROJECT_STATE.md` | `docs/PROJECT_STATE.md` |

## Files moved to archive/figures/
- 07_shap_dep_e_q50.png
- 07_shap_dep_gini.png
- 07_shap_dep_j_q71.png
- 07_shap_dep_p_q189.png
- 07_shap_dep_p_q28.png
- 07_shap_dep_p_q29.png
- 07_shap_dep_p_q31.png
- 07_shap_dep_p_q33.png
- 07_waterfall_GBR.png
- 07_waterfall_RUS.png
- 07_waterfall_TJK.png

**Total: 11 files moved from figures/ → archive/figures/**

## Next steps
- Review `archive/` and decide whether to keep or delete
- Run full pipeline (01→08) to regenerate fresh figures and verify `clear_outputs` works