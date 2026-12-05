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

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
NOTEBOOKS = ROOT / "notebooks"
SRC = ROOT / "src"
ARCHIVE = ROOT / "archive"
MANIFEST = ROOT / "MANIFEST"


def load_manifest():
    """Parse MANIFEST file: returns list of (folder, pattern, description)."""
    patterns = []
    if not MANIFEST.exists():
        print(f"WARNING: {MANIFEST} not found", file=sys.stderr)
        return patterns
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        if len(parts) >= 2:
            folder, pattern = parts[0], parts[1]
            desc = parts[2] if len(parts) > 2 else ""
            patterns.append((folder, pattern, desc))
    return patterns


def collect_references():
    """Collect all figure/table base names referenced in notebooks and src (for warnings only)."""
    refs = set()
    for path in list(NOTEBOOKS.glob("*.ipynb")) + list(SRC.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
            # Figure references: save_fig(anything, "name") or save_fig(anything, f"name{var}")
            for m in re.finditer(r'save_fig\([^,]+,\s*["\'](\d{2}_[a-zA-Z0-9_]+)["\']', text):
                refs.add(m.group(1))
            for m in re.finditer(r'save_fig\([^,]+,\s*f["\'](\d{2}_[a-zA-Z0-9_]+)', text):
                refs.add(m.group(1))
            # Table references
            for m in re.finditer(r'TAB\s*/\s*["\']([a-zA-Z0-9_]+(?:\.csv|\.json))["\']', text):
                refs.add(m.group(1).replace('.csv', '').replace('.json', ''))
            for m in re.finditer(r'read_csv\([^)]*["\']([a-zA-Z0-9_]+(?:\.csv))["\']', text):
                refs.add(m.group(1).replace('.csv', ''))
            for m in re.finditer(r'json\.load\([^)]*["\']([a-zA-Z0-9_]+(?:\.json))["\']', text):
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
    manifest_patterns = load_manifest()
    orphans = []

    for folder in (FIGURES, TABLES):
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT)
            if not matches_manifest(rel, manifest_patterns):
                orphans.append((f, rel))
    return orphans


def check_reference_warnings():
    """Scan references and warn about files in MANIFEST not referenced (optional)."""
    refs = collect_references()
    manifest_patterns = load_manifest()
    warnings = []

    for m_folder, m_pattern, m_desc in manifest_patterns:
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