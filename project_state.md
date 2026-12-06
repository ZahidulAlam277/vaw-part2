# PROJECT_STATE.md

## 1. Project Overview
AI-Driven Predictive Modeling of Violence Against Women — Part 2
Tests whether non-economic variables explain variance in country-level police-recorded sexual-violence rates beyond economic variables. N ≈ 51 countries. Correlational, not causal.

## 2. Current Snapshot (after full rerun 06-09)
**Last updated**: 2026-12-06

### Model Comparison (Table 1)
| Model | R² (mean) | R² (SD) | 95% CI |
|-------|-----------|---------|--------|
| dummy_mean | -0.041 | 0.024 | [-0.091, -0.005] |
| ridge_cv | 0.200 | 0.087 | [0.014, 0.324] |
| elasticnet_cv | 0.213 | 0.087 | [0.057, 0.343] |
| region_only_ridge | 0.275 | 0.062 | [0.149, 0.354] |
| rf_nested | 0.346 | 0.049 | [0.248, 0.406] |
| xgb_nested | 0.265 | 0.130 | [0.038, 0.427] |

**Best**: rf_nested (R² = 0.346)

### Hypothesis Test (Table 2) — FIXED_RF, 50 repeats
| Feature Set | n_features | R² (mean) | R² (SD) |
|-------------|------------|-----------|---------|
| E (economic) | 5 | 0.237 | 0.058 |
| R (rule of law) | 2 | -0.168 | 0.061 |
| P (patriarchy) | 4 | 0.286 | 0.057 |
| J (trust/justice) | 2 | -0.108 | 0.065 |
| cultural (R+P+J) | 8 | 0.220 | 0.056 |
| combined (E+R+P+J) | 13 | 0.376 | 0.047 |
| E+Region | 9 | 0.403 | 0.056 |
| Region-only | 4 | 0.309 | 0.035 |

**Key deltas (paired bootstrap 95% CI):**
- cultural − E: −0.017 [−0.323, 0.220]
- combined − E: +0.141 [−0.047, 0.293]
- combined − cultural: +0.157 [+0.056, 0.298]

**Permutation test**: p = 0.001 (observed R² = 0.334 > null 95th percentile)
**LOOCV R² (fixed RF, combined)**: 0.410

### LORO CV (GroupKFold by Region)
| Set | R² |
|-----|-----|
| E | -0.448 |
| cultural | -0.645 |
| combined | -0.415 |
| Region-only | -0.321 |

### SHAP (pruned set) — Group shares (bootstrap 95% CI)
- E: 43.0% [CI]
- P: 48.4% [CI]
- J: 5.6% [CI]
- R: 2.9% [CI]

Grouped permutation importance (delta R²):
- E: 0.177 ± 0.041
- P: 0.184 ± 0.048
- J: 0.042 ± 0.036
- R: -0.001 ± 0.026

### Robustness (13 variants)
- cultural beats E in 0/13 variants (gap consistently negative)
- combined beats E in 10/13 variants
- Base variant (06 fixed-config) R² = 0.378 vs 06 recorded 0.376 (diff = 0.003, within Monte Carlo tolerance)

### Alternative targets
- Serious assault: combined R² = 0.226, cultural − E = +0.260
- Sexual violence total: combined R² = 0.284, cultural − E = −0.194

## 3. Pipeline Status
- [x] 01_audit - Output audit
- [x] 02_clean_unodc - UNODC cleaning
- [x] 03_wvs_features - WVS feature engineering
- [x] 04_merge - Country merge
- [x] 05_eda - Exploratory data analysis
- [x] 06_modeling - Modeling & hypothesis test
- [x] 07_shap - SHAP explainability
- [x] 08_robustness - Robustness checks
- [x] 09_report - Final report generation

## 4. Reproducibility
- Verified: 06 run twice → identical tables (bitwise match)
- All random states fixed: SEED=42, n_jobs=1 for RF, explicit RNGs
- Pipeline uses ordered_features() for canonical column ordering

## 7. Key Methodological Notes
- Target: log1p(police-recorded rape rate, both sexes) — NOT female-only, NOT true prevalence
- N = 51 countries in merged analysis table
- Cultural variables do NOT add predictive information beyond economic ones (cultural − E = −0.017, p > 0.5)
- Combined set outperforms E alone (Δ = +0.14, bootstrap CI includes 0 but mostly positive)
- SHAP shows P (patriarchy) and E (economic) dominate; direction: higher patriarchy → LOWER recorded rates (consistent with reporting bias, NOT less violence)
- All models are correlational; no causal claims