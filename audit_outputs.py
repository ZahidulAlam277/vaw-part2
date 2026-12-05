#!/usr/bin/env python3
"""Audit figures/ and tables/ for files not referenced in notebooks/ or src/.

Usage:
    python audit_outputs.py          # list orphans
    python audit_outputs.py --fix    # move orphans to archive/
"""
import sys
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
NOTEBOOKS = ROOT / "notebooks"
SRC = ROOT / "src"
ARCHIVE = ROOT / "archive"


def collect_references():
    """Collect all figure/table base names referenced in notebooks and src."""
    refs = set()
    for path in list(NOTEBOOKS.glob("*.ipynb")) + list(SRC.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
            # Figure references: save_fig(plt.gcf(), "02_target_distribution") or save_fig(fig, "...")
            # Match save_fig(anything, "name") pattern
            for m in re.finditer(r'save_fig\([^,]+,\s*["\'](\d{2}_[a-zA-Z0-9_]+)["\']', text):
                refs.add(m.group(1))
            # Also match f-string patterns like save_fig(plt.gcf(), f"07_shap_dep_{FEATS[j]}")
            for m in re.finditer(r'save_fig\([^,]+,\s*f["\'](\d{2}_[a-zA-Z0-9_]+)', text):
                refs.add(m.group(1))
            # Table references: TAB / "model_comparison.csv" or TAB / "best_config.json"
            for m in re.finditer(r'TAB\s*/\s*["\']([a-zA-Z0-9_]+(?:\.csv|\.json))["\']', text):
                refs.add(m.group(1).replace('.csv', '').replace('.json', ''))
            # Also catch pd.read_csv(TAB / "xxx.csv") patterns
            for m in re.finditer(r'read_csv\([^)]*["\']([a-zA-Z0-9_]+(?:\.csv))["\']', text):
                refs.add(m.group(1).replace('.csv', ''))
            # json.load(open(TAB / "xxx.json"))
            for m in re.finditer(r'json\.load\([^)]*["\']([a-zA-Z0-9_]+(?:\.json))["\']', text):
                refs.add(m.group(1).replace('.json', ''))
        except Exception as e:
            print(f"Warning: could not read {path}: {e}", file=sys.stderr)
    return refs


def find_orphans():
    """Return list of orphan files (Path, relative_name)."""
    refs = collect_references()
    orphans = []

    for folder in (FIGURES, TABLES):
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if not f.is_file():
                continue
            stem = f.stem
            # Check if stem is in refs (for figures without .png, tables without .csv/.json)
            if stem not in refs:
                orphans.append((f, f.relative_to(ROOT)))
    return orphans


def main():
    fix = "--fix" in sys.argv

    orphans = find_orphans()

    if not orphans:
        print("No orphans found.")
        return 0

    print(f"Found {len(orphans)} orphan(s):")
    for abs_path, rel_path in orphans:
        print(f"  {rel_path}")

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