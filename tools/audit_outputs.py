#!/usr/bin/env python3
"""Audit figures/ and tables/ for files not matching MANIFEST patterns.

Usage:
    python audit_outputs.py          # list orphans (files not matching any MANIFEST pattern)
    python audit_outputs.py --fix    # move orphans to archive/
    python audit_outputs.py --warn   # also show reference-scan warnings
"""
import sys
import re
import shutil
import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
NOTEBOOKS = ROOT / "notebooks"
SRC = ROOT / "src"
ARCHIVE = ROOT / "archive"

# MANIFEST patterns embedded directly (single source of truth)
# Each entry: (folder, pattern, description)
MANIFEST_PATTERNS = [
    # Figures - static names from notebooks
    ("figures", "02_target_distribution.png", "02: rate histograms"),
    ("figures", "02_top_bottom10.png", "02: top/bottom 10 bars"),
    ("figures", "04_data_flow.png", "04: data flow diagram"),
    ("figures", "05_missingness_heatmap.png", "05: missingness heatmap"),
    ("figures", "05_y_distribution.png", "05: Y distributions"),
    ("figures", "05_feature_distributions.png", "05: feature distributions"),
    ("figures", "05_scatter_top_features.png", "05: top-6 scatter vs log Y"),
    ("figures", "05_boxplots_region.png", "05: region boxplots"),
    ("figures", "05_correlation_heatmap.png", "05: feature correlation heatmap"),
    ("figures", "06_model_comparison.png", "06: model comparison bar chart"),
    ("figures", "06_pred_vs_actual.png", "06: predicted vs actual + residuals"),
    ("figures", "06_hypothesis_test.png", "06: hypothesis test bar chart"),
    ("figures", "06_permutation_test.png", "06: permutation test histogram"),
    ("figures", "07_shap_beeswarm.png", "07: SHAP beeswarm"),
    ("figures", "07_shap_bar.png", "07: SHAP mean|SHAP| bar"),
    ("figures", "07_shap_group_shares.png", "07: SHAP group shares with CI"),
    ("figures", "08_robustness.png", "08: robustness variants"),
    ("figures", "08_loco_influence.png", "08: leave-one-country-out influence"),
    # Figures - dynamic patterns from notebook 07 (wildcards)
    ("figures", "07_shap_dep_*.png", "07: SHAP dependence plots (dynamic, top 5 features)"),
    ("figures", "07_waterfall_*.png", "07: SHAP waterfall plots (dynamic, 4 countries)"),
    # Tables - static names from notebooks
    ("tables", "model_comparison.csv", "06: model comparison results"),
    ("tables", "chosen_params.csv", "06: nested CV chosen parameters"),
    ("tables", "hypothesis_feature_sets.csv", "06: hypothesis test feature sets"),
    ("tables", "oof_predictions.csv", "06: out-of-fold predictions"),
    ("tables", "best_config.json", "06: best model config"),
    ("tables", "feature_pruning.csv", "05: feature pruning decisions"),
    ("tables", "merged_countries.csv", "04: merged countries summary"),
    ("tables", "loc_influence_eda.csv", "05: leave-one-country-out influence (EDA)"),
    ("tables", "shap_group_shares.csv", "07: SHAP group shares"),
    ("tables", "shap_grouped_permutation.csv", "07: grouped permutation importance"),
    ("tables", "shap_direction.csv", "07: SHAP direction table"),
    ("tables", "spearman_vs_y.csv", "05: Spearman correlations vs Y"),
    ("tables", "robustness.csv", "08: robustness variants"),
    ("tables", "loco_influence.csv", "08: leave-one-country-out influence"),
    ("tables", "loro_cv.csv", "08: leave-one-region-out CV"),
    # Data - interim
    ("data/interim", "unodc_country.csv", "02: cleaned UNODC country table"),
    ("data/interim", "wvs_country_features.csv", "03: WVS country features"),
    ("data/interim", "index_alphas.csv", "05: Cronbach alphas for indices"),
    ("data/interim", "item_total_corr.csv", "05: item-total correlations"),
    # Data - processed
    ("data/processed", "model_table.csv", "04: merged analysis table"),
    ("data/processed", "feature_set.json", "05: feature sets (full + pruned)"),
]


def collect_references():
    """Collect all figure/table base names referenced in notebooks and src (for warnings only)."""
    refs = set()
    for path in list(NOTEBOOKS.glob("*.ipynb")) + list(SRC.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
            # Figure references: save_fig(anything, "name") or save_fig(anything, f"name{var}")
            # Handle both regular quotes and JSON-escaped quotes (\") in notebooks
            for m in re.finditer(r'save_fig\([^,]+,\s*["\'](\d{2}_[a-zA-Z0-9_]+)["\']', text):
                refs.add(m.group(1))
            for m in re.finditer(r'save_fig\([^,]+,\s*\\"(\d{2}_[a-zA-Z0-9_]+)\\"', text):
                refs.add(m.group(1))
            for m in re.finditer(r'save_fig\([^,]+,\s*f["\'](\d{2}_[a-zA-Z0-9_]+)', text):
                refs.add(m.group(1))
            for m in re.finditer(r'save_fig\([^,]+,\s*f\\"(\d{2}_[a-zA-Z0-9_]+)', text):
                refs.add(m.group(1))
            # Table references
            for m in re.finditer(r'TAB\s*/\s*["\']([a-zA-Z0-9_]+(?:\.csv|\.json))["\']', text):
                refs.add(m.group(1).replace('.csv', '').replace('.json', ''))
            for m in re.finditer(r'TAB\s*/\s*\\"([a-zA-Z0-9_]+(?:\.csv|\.json))\\"', text):
                refs.add(m.group(1).replace('.csv', '').replace('.json', ''))
            for m in re.finditer(r'read_csv\([^)]*["\']([a-zA-Z0-9_]+(?:\.csv))["\']', text):
                refs.add(m.group(1).replace('.csv', ''))
            for m in re.finditer(r'read_csv\([^)]*\\"([a-zA-Z0-9_]+(?:\.csv))\\"', text):
                refs.add(m.group(1).replace('.csv', ''))
            for m in re.finditer(r'json\.load\([^)]*["\']([a-zA-Z0-9_]+(?:\.json))["\']', text):
                refs.add(m.group(1).replace('.json', ''))
            for m in re.finditer(r'json\.load\([^)]*\\"([a-zA-Z0-9_]+(?:\.json))\\"', text):
                refs.add(m.group(1).replace('.json', ''))
        except Exception as e:
            print(f"Warning: could not read {path}: {e}", file=sys.stderr)
    return refs


def matches_manifest(rel_path, manifest_patterns):
    """Check if a relative path matches any MANIFEST pattern for its folder."""
    folder = rel_path.parts[0] if rel_path.parts else ""
    name = rel_path.name
    for m_folder, m_pattern, _ in manifest_patterns:
        if m_folder == folder and fnmatch.fnmatch(name, m_pattern):
            return True
    return False


def find_orphans():
    """Return list of orphan files (Path, relative_name) - files not matching MANIFEST."""
    orphans = []

    for folder in (FIGURES, TABLES):
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT)
            if not matches_manifest(rel, MANIFEST_PATTERNS):
                orphans.append((f, rel))
    return orphans


def check_reference_warnings():
    """Scan references and warn about files in MANIFEST not referenced (optional)."""
    refs = collect_references()
    warnings = []

    for m_folder, m_pattern, m_desc in MANIFEST_PATTERNS:
        # Expand wildcards to check actual files
        folder_path = ROOT / m_folder
        if not folder_path.exists():
            continue
        matched = False
        for f in folder_path.iterdir():
            if f.is_file() and fnmatch.fnmatch(f.name, m_pattern):
                stem = f.stem
                # Check if stem or full name is in refs
                if stem in refs or f.name in refs or f.name.replace('.png', '') in refs:
                    matched = True
                    break
        if not matched:
            warnings.append(f"  {m_folder}/{m_pattern} ({m_desc}) - no code reference found")

    # Count checks for dynamic patterns
    dep_files = list(FIGURES.glob("07_shap_dep_*.png"))
    if len(dep_files) > 5:
        warnings.append(f"  COUNT: {len(dep_files)} files match figures/07_shap_dep_*.png (expected ≤5)")
    waterfall_files = list(FIGURES.glob("07_waterfall_*.png"))
    if len(waterfall_files) > 4:
        warnings.append(f"  COUNT: {len(waterfall_files)} files match figures/07_waterfall_*.png (expected ≤4)")

    return warnings


def main():
    fix = "--fix" in sys.argv
    warn = "--warn" in sys.argv or fix

    orphans = find_orphans()

    if not orphans:
        print("No orphans found (all files match MANIFEST patterns).")
    else:
        print(f"Found {len(orphans)} orphan(s) not matching any MANIFEST pattern:")
        for abs_path, rel_path in orphans:
            print(f"  {rel_path}")

    if warn:
        ref_warnings = check_reference_warnings()
        if ref_warnings:
            print("\nReference-scan warnings (files in MANIFEST but not referenced in code):")
            for w in ref_warnings:
                print(w)

    if fix:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        for abs_path, rel_path in orphans:
            dest = ARCHIVE / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(abs_path), str(dest))
            print(f"  moved -> {dest.relative_to(ROOT)}")
        print(f"Done. {len(orphans)} file(s) moved to archive/")

    return 0


if __name__ == "__main__":
    sys.exit(main())