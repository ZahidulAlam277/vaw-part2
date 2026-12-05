# AI-Driven Predictive Modeling of Violence Against Women — Part 2

Tests whether non-economic variables (religious values, patriarchal norms,
institutional justice) explain variance in country-level police-recorded
sexual-violence rates **beyond** economic variables. N ≈ 51 countries
(UNODC rape rate 2016–2024 × WVS Wave 7 attitudes). Correlational, not causal.

## Layout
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

## Run order
`01_audit` → `02_clean_unodc` → `03_wvs_features` → `04_merge` → `05_eda` →
`06_modeling` → `07_shap` → `08_robustness`. Seed 42 everywhere, CPU only.

## Key label
The target is **police-recorded rape rate (both sexes)** — NOT female-only,
NOT true prevalence. Labeled that way in every figure and table.
