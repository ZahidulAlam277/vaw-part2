# PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)

Last updated: 2026-12-07 | by: full rerun 02-09 clean; 08 parity tolerance 1e-9 -> 1e-6; snapshot refreshed; audit 0 orphans

## 1. Status by notebook
| NB | status | note |
|---|---|---|
| 01 audit | done | soft checks only; not rerun this pass |
| 02 clean_unodc | done (rerun 2026-12-07) | remove no-op `assert ... or True` |
| 03 wvs_features | done | Q173 NaN fix and Q32 flip logic in place; not rerun this pass |
| 04 merge | done (rerun 2026-12-07) | N=51; data-flow figure fixed; `E_FEATS` still typed |
| 05 eda | done (rerun 2026-12-07), patches pending | thresholds typed; `spearman_vs_y.csv` now created; LOCO needs repeats |
| 06 modeling | done (rerun 2026-12-07), patches pending | see TODO 4; took about 60 min |
| 07 shap | done (rerun 2026-12-07), patches pending | GBR waterfall overwritten; stray figures; took about 9 min |
| 08 robustness | done (rerun 2026-12-07) | parity check passes at atol 1e-6 (06 reference rounded to 6 dp); all variants still 20 repeats except base (TODO 7); took about 34 min |
| 09 report | done (rerun 2026-12-07) | ran on refreshed 08 tables; no error outputs |

## 2. Latest results snapshot (last executed run 2026-12-07; refresh after every run)
Source tables: tables/model_comparison.csv, hypothesis_feature_sets.csv, robustness.csv, shap_*.csv, loro_cv.csv, best_config.json.
- N = 51 countries; 13 pruned features (E: e_q287, e_q288, e_q50, gini, log_gdp | R: r_q164, r_q173 |
  P: p_q189, p_q28, p_q31, p_q32 | J: j_q71, trust_index); full set 19.
- Missing: gini 11/51 (AND HKG JOR MAC NIR NZL PRI SGP SVK UZB VEN), log_gdp 3 (AND NIR VEN). Not re-checked this run.
- Models (50 repeats; nested 10): dummy -0.041, ridge_cv 0.200, elasticnet_cv 0.213, region_only_ridge 0.275,
  rf_nested 0.346, xgb_nested 0.265.
- FIXED_RF feature sets: E 0.256, R -0.168, P 0.285, J -0.108, cultural 0.195, combined 0.378,
  E+Region 0.380, Region-only 0.309, cultural+Region 0.331.
- Paired bootstrap deltas (2000 resamples): cultural-E -0.060 [-0.362, 0.170]; combined-E 0.125 [-0.062, 0.277];
  combined-cultural 0.185 [0.087, 0.316]; E+Region - Region-only 0.083 [-0.063, 0.240].
- LOOCV 0.456 (best_config.json). Permutation p = 0.001 (observed and null mean not re-read this run).
- Leave-one-region-out R2: E -0.449, cultural -0.645, combined -0.415, Region-only -0.321 (nothing transfers across regions).
- SHAP group shares, pruned (bootstrap 95% CI): E 45.7 [21.9, 63.5], P 42.7 [21.5, 62.9], J 7.0 [3.2, 21.4], R 4.6 [1.9, 13.4].
  Full set: E 30.0, P 60.9, J 4.8, R 4.3.
- Grouped permutation dR2: E 0.141, R -0.012, P 0.121, J 0.003.
- Robustness (08, 13 variants): base reproduces 06 (combined 0.378). Gap cultural-E ranges from -0.22 (drop GBR+NIR) to +0.29 (without gini) across variants.
  Dropping gini drops E to -0.116; combined falls to 0.214 without gini. Treat the E set as fragile to gini handling.
- Directions: not re-checked this run. Previously P (except p_q189) and R negative, E positive, J negative.
- No IQR or |z|>3 outliers on log Y (checked on Dec 6 run; not re-checked this run).
- Dec 6 values for comparison: LOOCV 0.410, cultural-E -0.017, combined-E 0.141. The rerun moved these, so the Dec 6 figures are superseded.

## 3. Interpretation guardrails
- Region alone explains about as much as the best model; cultural+Region beats Region-only by only +0.022 (CI not yet computed).
- Combined beats cultural alone (CI excludes 0), but cultural vs economics is inconclusive (CI spans 0 and flips sign with gini handling).
- Conclusion so far: inconclusive at N=51. Do not claim culture beats economics. Do not claim patriarchy raises violence.

## 4. TODO (ordered; tick when done and move to change log)
1. [x] Hygiene: place CLAUDE.md, tools/*.py; git init; run audit; archive orphans (`--fix`). Done 2026-12-07: audit 0 orphans; approved deletions done; caches removed.
2. [x] Canonical feature order helper `ordered_features(fs)`; used in 06, 07, 08 (already in generators; confirmed 2026-12-07).
3. [ ] 09: P-direction from shap_direction.csv + spearman_vs_y.csv (no default sign, no pseudo-rho);
       fix scatter takeaway; read missing countries and repeat counts from tables/config; "both sexes".
4. [ ] 06: add cultural+Region, combined+Region and deltas vs Region-only with bootstrap CIs; plot bootstrap CIs
       instead of SD across splits; `obs = perm_r2(y)`; per-repeat MAE/RMSE for nested models; report LORO.
5. [ ] 07: next-largest residual if country already shown; remove stray `plt.figure()`; SHAP bootstrap explains original X; parallelize.
6. [ ] 05/08 leave-one-country-out with >=10 repeats per drop.
7. [ ] 08: all variants 50 repeats; paired-bootstrap CI of the gap per variant; add `n_years >= 3` variant.
8. [ ] Check `make_model` order: Scaler -> KNNImputer (swap if reversed) and re-run everything.
9. [ ] Move thresholds and typed lists to config; remove no-op assert in 02.
10. [ ] `run_all.py` (nbconvert 01..09, stop on error). Ad hoc run 2026-12-07 used nbconvert in sequence with stop-on-error.
11. [ ] Run 01-09 clean; regenerate this snapshot; build Part 2 slides from `docs/part2_figure_list.md`.

## 5. Decisions (full log: docs/decisions.md)
- Target = recorded rape rate (both sexes); window 2016-2024; mean over years.
- NIR kept in main analysis, drop-NIR reported alongside (decided after seeing robustness plot).
- Pruning rule pre-declared: cluster at |rho|>0.85, keep index if alpha>=0.7 else best item-total item, then VIF<10; p_q189 always kept.
- Q174 excluded; V group sensitivity only.
- Parity tolerance for 08 vs 06 base: atol 1e-6, because 06 reference values are stored rounded to 6 dp (2026-12-07).

## 6. Open questions
- Does `make_model` impute before scaling? (src/cv.py not yet reviewed)
- Does culture add anything beyond Region once bootstrap CIs are computed?
- Why does dropping gini move the E-set R2 from 0.256 to -0.116? Check whether gini missingness drives it.

## 7. Change log (last 10)
- 2026-12-06: tracker created.
- 2026-12-07: approved deletions done (generate_06_figs.py, run_robustness*.py, generate_report.py, diagnose_diff.py, root project_state.md, archive/); caches removed.
- 2026-12-07: 08 parity check failed at atol 1e-9 (diffs 1.5e-7 to 2.3e-7, rounding in 06 reference). Changed to 1e-6 in src and notebook. Rerun 08 and 09 clean.
- 2026-12-07: full rerun 02-09 in sequence; results snapshot refreshed. Several headline numbers moved vs Dec 6 (see section 2).
