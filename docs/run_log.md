# Run log (Part 2)

One row per notebook execution that changed something: notebook, what changed,
key numbers, checks passed. Appended as work proceeds.

- **01_audit** — rewritten: config.EXPECTED soft warnings replace hard asserts;
  have/missing table derived from the data. All 6 checks PASS. UNODC 34,974 rows /
  159 countries / 2003-2024; WVS 97,220 respondents / 66 countries; primary target
  2,189 rows / 153 countries. No figures.
- **02_clean_unodc** — rewritten around config (UK_MAP, EXCLUDE_CODES,
  WINDOW_MAIN, target_filter). 127 countries after window; 2 zero-rate countries
  (AND, OMN... actually OMN+VAT+AND rows; 2 countries flagged) kept; no duplicate
  country-year (asserted). Figures checked visually: OK, titles show N.
- **03_wvs_features** — rewritten from VARIABLE_SPEC. Q173 NaN preserved
  (2,652 == 2,652 raw missing); no negative codes; all item means inside scale
  bounds; Q32 kept 5-x (r=0.230 with other P items, logged); _pct columns dropped;
  vectorized weighted means; alphas: R=0.780, P=0.656, J=0.778 (pooled);
  log_gdp valid 61/66, gini 52/66; survey_year + n_resp saved. 66 countries.
- **04_merge** — iso duplicate fixed (UNODC copy kept, WVS dropped, assert no
  dup columns); dropped-country lists derived from data; data-flow figure
  verified visually (all boxes/arrows, N=51); merged_countries.csv saved with
  missing-E-features per country. N = 51. Missing log_gdp: AND/NIR/VEN (3);
  missing gini: 11 countries.
- **05_eda** — rewritten. No features dropped by >30% rule (max missing: gini
  22%). All candidates ranked by |Spearman|: p_q31 -0.597, p_q33 -0.585, gini
  +0.583, p_q29 -0.575, patriarchy_index -0.510 (top-6 scatter). Region
  boxplots annotated with n (Africa n=3 kept, Other n=1). No IQR/|z|>3 outliers
  on Y; feature-wise |z|>3: p_q32 MMR, e_q50 ZWE, v_q191 PHL. LOCO influence
  (FIXED_RF, full raw items): OOF R2 = 0.362; most influential GTM (-0.102),
  GRC, COL. Pruning (pre-declared rule): clusters at |rho|>0.85 kept e_q287,
  e_q288, e_q50, gini, log_gdp, j_q71, p_q28, p_q31, p_q32, p_q189, r_q164,
  r_q173, trust_index; VIF iteration dropped religiosity_index (34.3) and
  p_q30 (16.0). Pruned set = 13 features, max VIF 6.8, no residual pair
  |rho|>0.85. feature_set.json + feature_pruning.csv saved. V-group leakage
  into pruned set and trust_index group-code bug found and fixed during run.
- **05_eda (re-run)** — bug fix: boxplot n labels were placed in median-sorted
  order while the pandas boxplot axis is alphabetical, so the counts sat on the
  wrong boxes (Africa showed n=21). Labels now iterate over
  `sorted(df["Region_p"].unique())`. Verified: Africa n=3, Americas n=14,
  Asia n=21, Europe n=12, Other n=1 (sum 51). No other cells changed; tables
  reproduce identically.
- **06_modeling** — rewritten. Comparison (50 repeats, shuffled 5-fold pooled
  OOF R2): dummy -0.041, ridge 0.172, elasticnet 0.207, region-only 0.275,
  rf_nested 0.355 (TRUE nested CV, 10 outer repeats x inner 3-fold),
  xgb_nested 0.271. Hypothesis (FIXED_RF, identical folds): E 0.237, R -0.168,
  P 0.286, J -0.108, cultural 0.220, combined 0.376; combined - E = +0.141
  [-0.047, 0.293] paired country-bootstrap, better in 98% of repeats;
  combined - cultural = +0.157 [0.056, 0.298], 100%; cultural - E = -0.017
  [-0.323, 0.220], 40% (cultural alone adds nothing beyond E). Permutation
  test: observed 0.365 vs null mean -0.128, p = (0+1)/(1000+1) = 0.0010.
  LOOCV cross-check 0.410. LORO (GroupKFold by region): all sets negative.
  Bug fixed during run: nested_cv returns no rmse/mae keys -> summarize
  derives them from pooled OOF. All 4 figures verified visually. Tables:
  model_comparison, chosen_params (100 outer folds), hypothesis_feature_sets,
  oof_predictions, best_config.
