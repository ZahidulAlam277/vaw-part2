# Part 2 figure list (presentation order)

_Takeaways computed from tables/*.csv._

1. **figures/04_data_flow.png** - UNODC + WVS merge leaves N = 51 usable countries.
2. **figures/02_target_distribution.png** - Recorded rape rate is right-skewed; log1p(rate) is the modeling target.
3. **figures/05_scatter_top_features.png** - Top features by |Spearman| vs log Y - strongest univariate associations shown with rho in the titles (e.g. e_q287).
4. **figures/05_correlation_heatmap.png** - Feature-feature Spearman correlations (never Y) - basis of the pre-declared pruning rule.
5. **figures/06_model_comparison.png** - rf_nested reaches OOF R2 = 0.355 vs dummy -0.041.
6. **figures/06_pred_vs_actual.png** - Out-of-fold predictions track actual log rates; the largest residuals are labelled.
7. **figures/06_hypothesis_test.png** - cultural - E delta R2 = -0.017 [-0.323, 0.22] on identical folds.
8. **figures/06_permutation_test.png** - Observed R2 sits outside the 1000-shuffle null (p = 0.0010).
9. **figures/07_shap_group_shares.png** - SHAP group shares with bootstrap CIs; P share = 48.4% (pruned) vs 64.9% (full, near-duplicates).
10. **figures/07_shap_beeswarm.png** - What the model uses per country (in-sample explanations).
11. **figures/08_robustness.png** - cultural beats E in 3 of 13 variants.
12. **figures/08_loco_influence.png** - Leave-one-country-out influence; most influential: NIR, AND, GRC.
