"""Convert simple cell lists into .ipynb files. One-off utility.
Run:  python src/build_nb.py
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def build(name: str, cells: list):
    """cells: list of ('md'|'code', source_string)"""
    import itertools
    nb = {
        "cells": [
            {
                "cell_type": "markdown" if t == "md" else t,
                "id": f"cell-{n:03d}",
                "metadata": {},
                "source": s.splitlines(keepends=True),
                **({"outputs": [], "execution_count": None} if t == "code" else {}),
            }
            for n, (t, s) in enumerate(cells)
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = NB_DIR / f"{name}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)
