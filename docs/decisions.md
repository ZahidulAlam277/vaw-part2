# Methodological decisions log (Part 2)

Format: what — why — decided before or after seeing results. Newest at the bottom.
Notebook code also appends entries programmatically via `vaw_pipeline.log_decision`.

- **No venv on this machine** — global `D:\Python\python.exe` (3.13.7) has all
  required packages (pandas 3.0, sklearn 1.9, xgboost 3.4, shap 0.54). All
  notebooks/tests run with it. — decided before seeing results (environment fact).
- **Notebooks stay generated from `src/nb_XX.py` via `src/build_nb.py`** — keeps
  notebook code reviewable/diffable as text. — before results.
- **All constants centralised in `src/config.py`** (paths, seed, windows, UK map,
  target filters, expectations, model config, bootstrap sizes, VARIABLE_SPEC) —
  the task requires zero hard-coded numbers in notebooks. — before results.
- **Groups derived from `config.VARIABLE_SPEC`**, final feature lists loaded from
  `data/processed/feature_set.json` (written by 05) — prevents notebook-side
  string-pattern drift. — before results.
- **Pre-declared feature-pruning rule (05)**: hierarchical clustering of
  feature–feature Spearman correlations at |rho| > 0.85 (features only, never Y);
  per cluster keep the composite index if its Cronbach alpha >= 0.7, else the raw
  item with the highest item-total correlation; Q189 (wife-beating) always kept as
  a separate P feature; afterwards iteratively drop the highest-VIF feature until
  all VIF < 10. — before results.
- **Permutation test uses one fixed shuffled 5-fold partition (seed 42)** with
  FIXED_RF, 1000 y-shuffles, p = (k+1)/(n+1). Repeating 50-repeat CV inside every
  permutation is computationally unnecessary for the null comparison; the observed
  statistic is the OOF R2 on the same single partition. — before results.
- **Robustness variants use 50-repeat CV for the base variant** (must equal 06's
  fixed-config result to 1e-9) **and 20 repeats for the other variants** (compute
  budget; SDs still reported). — before results.

- **Q32 direction: keep agree=patriarchal (5-x)** — why: correlation of the 5-x recode with the mean of Q28/Q29/Q30/Q31/Q33 is 0.230 (negative would mean the recode loads against the other P items) — decided: before seeing any model results (item-correlation check only)

- **Q32 direction: keep agree=patriarchal (5-x)** — why: correlation of the 5-x recode with the mean of Q28/Q29/Q30/Q31/Q33 is 0.230 (negative would mean the recode loads against the other P items) — decided: before seeing any model results (item-correlation check only)

- **Q32 direction: keep agree=patriarchal (5-x)** — why: correlation of the 5-x recode with the mean of Q28/Q29/Q30/Q31/Q33 is 0.230 (negative would mean the recode loads against the other P items) — decided: before seeing any model results (item-correlation check only)

- **Q32 direction: keep agree=patriarchal (5-x)** — why: correlation of the 5-x recode with the mean of Q28/Q29/Q30/Q31/Q33 is 0.230 (negative would mean the recode loads against the other P items) — decided: before seeing any model results (item-correlation check only)

- **NIR kept in main analysis, drop-NIR reported alongside** — why: NIR is a separate legal/recording jurisdiction within the UK; robustness variant 6 shows the effect of dropping it — decided: AFTER seeing the robustness plot (transparent about the timing)

- **NIR kept in main analysis, drop-NIR reported alongside** — why: NIR is a separate legal/recording jurisdiction within the UK; robustness variant 6 shows the effect of dropping it — decided: AFTER seeing the robustness plot (transparent about the timing)

- **NIR kept in main analysis, drop-NIR reported alongside** — why: NIR is a separate legal/recording jurisdiction within the UK; robustness variant 6 shows the effect of dropping it — decided: AFTER seeing the robustness plot (transparent about the timing)
