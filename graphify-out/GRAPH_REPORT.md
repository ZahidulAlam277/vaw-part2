# Graph Report - Fahad project  (2026-12-07)

## Corpus Check
- 30 files · ~19,829 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 25 file(s) not represented in the graph (top: .csv 15, .ipynb 9, (none) 1)
- WARNING: 25 of 84 files seen (30%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 191 nodes · 270 edges · 16 communities (10 shown, 6 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 7 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2624d030`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- cv.py
- vaw_pipeline.py
- log_decision
- test_pipeline.py
- sys
- config.py
- audit_outputs.py
- Project CLAUDE.md
- PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)
- Results summary (Part 2)
- Assumptions — WVS Wave 7 wording and recode directions (VERIFIED)
- AI-Driven Predictive Modeling of Violence Against Women — Part 2
- .claude/CLAUDE.md
- feature_dictionary.md
- part2_figure_list.md
- run_log.md

## God Nodes (most connected - your core abstractions)
1. `build()` - 12 edges
2. `Project CLAUDE.md` - 9 edges
3. `make_model()` - 8 edges
4. `Results summary (Part 2)` - 8 edges
5. `PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)` - 8 edges
6. `Assumptions — WVS Wave 7 wording and recode directions (VERIFIED)` - 7 edges
7. `paired_country_bootstrap()` - 6 edges
8. `repeated_oof_r2()` - 6 edges
9. `alpha_if_dropped()` - 5 edges
10. `leave_one_region_out()` - 5 edges

## Surprising Connections (you probably didn't know these)
- `4. TODO (ordered; tick when done and move to change log)` --references--> `make_model()`  [INFERRED]
  docs/PROJECT_STATE.md → src/cv.py
- `6. Open questions` --references--> `make_model()`  [INFERRED]
  docs/PROJECT_STATE.md → src/cv.py
- `Methodological decisions log (Part 2)` --references--> `log_decision()`  [INFERRED]
  docs/decisions.md → src/vaw_pipeline.py
- `test_uk_mapping()` --calls--> `load_unodc()`  [INFERRED]
  tests/test_pipeline.py → src/vaw_pipeline.py
- `test_uk_mapping()` --calls--> `target_filter()`  [INFERRED]
  tests/test_pipeline.py → src/vaw_pipeline.py

## Import Cycles
- None detected.

## Communities (16 total, 6 thin omitted)

### Community 0 - "cv.py"
Cohesion: 0.07
Nodes (14): 4. TODO (ordered; tick when done and move to change log), 6. Open questions, boot_counts(), boot_r2_draws(), ci95(), leave_one_country_out(), one(), leave_one_region_out() (+6 more)

### Community 1 - "vaw_pipeline.py"
Cohesion: 0.07
Nodes (17): clean_axes(), palette(), save_fig(), alpha_if_dropped(), check_soft(), clear_outputs(), cronbach_alpha(), item_total_corr() (+9 more)

### Community 3 - "test_pipeline.py"
Cohesion: 0.12
Nodes (6): weighted_mean_df(), feature_set(), model_table(), test_base_variant_equals_06(), test_q173_nan_preserved(), wvs_features()

### Community 4 - "sys"
Cohesion: 0.21
Nodes (4): build(), main(), resolve(), text_outputs()

### Community 6 - "audit_outputs.py"
Cohesion: 0.23
Nodes (5): check_reference_warnings(), collect_references(), find_orphans(), main(), matches_manifest()

### Community 8 - "Project CLAUDE.md"
Cohesion: 0.20
Nodes (9): 1. Project Overview, 2. Key Files, 3. Src Layout, 4. Run Order, 5. Key Label, 6. Figure/Table Management, 7. Audit Rules (tools/audit_outputs.py), graphify (+1 more)

### Community 9 - "PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)"
Cohesion: 0.29
Nodes (6): 1. Status by notebook, 2. Latest results snapshot (last executed run 2026-12-07; refresh after every run), 3. Interpretation guardrails, 5. Decisions (full log: docs/decisions.md), 7. Change log (last 10), PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)

### Community 10 - "Results summary (Part 2)"
Cohesion: 0.22
Nodes (8): Data and target, Hypothesis test: economic vs cultural vs combined (FIXED_RF, identical folds), Limitations, Model comparison (50 repeats of shuffled 5-fold; nested models: 10), Results summary (Part 2), Robustness and influence, What can and cannot be concluded, What the model uses (SHAP, in-sample explanations)

### Community 11 - "Assumptions — WVS Wave 7 wording and recode directions (VERIFIED)"
Cohesion: 0.25
Nodes (7): Assumptions — WVS Wave 7 wording and recode directions (VERIFIED), Demographics, E — Economic, J — Institutional trust, P — Patriarchal norms, R — Religiosity, V — Violence acceptance (sensitivity only)

### Community 12 - "AI-Driven Predictive Modeling of Violence Against Women — Part 2"
Cohesion: 0.40
Nodes (4): AI-Driven Predictive Modeling of Violence Against Women — Part 2, Key label, Layout, Run order

## Knowledge Gaps
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)` connect `PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)` to `cv.py`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Should `cv.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07435897435897436 - nodes in this community are weakly interconnected._
- **Why does `4. TODO (ordered; tick when done and move to change log)` connect `cv.py` to `PROJECT_STATE.md - live tracker (UPDATE IN PLACE after each task; never delete sections; keep under 150 lines)`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Should `vaw_pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07179487179487179 - nodes in this community are weakly interconnected._
- **Should `test_pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12418300653594772 - nodes in this community are weakly interconnected._