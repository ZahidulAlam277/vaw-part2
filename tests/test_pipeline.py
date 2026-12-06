"""Pipeline tests for the VAW capstone (Part 2).

Reads saved artifacts; only the Q173 check re-reads raw WVS columns.
Run:  pytest tests/ -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import EXCLUDE_CODES, EXPECTED, TARGET, UK_MAP  # noqa: E402
from vaw_pipeline import load_unodc, target_filter  # noqa: E402


@pytest.fixture(scope="module")
def model_table():
    return pd.read_csv(ROOT / "data" / "processed" / "model_table.csv")


@pytest.fixture(scope="module")
def wvs_features():
    return pd.read_csv(ROOT / "data" / "interim" / "wvs_country_features.csv")


@pytest.fixture(scope="module")
def feature_set():
    return json.load(open(ROOT / "data" / "processed" / "feature_set.json"))


def test_uk_mapping():
    """After the config UK_MAP: GBR + NIR present, no sub-national codes left."""
    t = target_filter(load_unodc())
    mapped = t["Iso3_code"].replace(UK_MAP)
    mapped = mapped[~mapped.isin(EXCLUDE_CODES)]
    codes = set(mapped.unique())
    assert {"GBR", "NIR"} <= codes, f"UK codes after mapping: {sorted(codes)}"
    assert not any("_" in c for c in codes), "sub-national codes remain"


def test_no_duplicate_columns(model_table):
    assert not model_table.columns.duplicated().any()
    assert "iso.1" not in model_table.columns


def test_no_negative_codes(wvs_features):
    qcols = [c for c in wvs_features.columns if c.startswith(("p_", "r_", "j_",
                                                              "e_", "v_"))]
    assert not (wvs_features[qcols] < 0).any().any()


def test_q173_nan_preserved():
    """Saved r_q173 must equal a recomputation with NaN preserved; a NaN->0
    bug would push the country means up (zeros in the numerator/denominator)."""
    from vaw_pipeline import weighted_mean_df
    raw = pd.read_csv(
        ROOT / "data" / "raw" / "WVS_Cross-National_Wave_7_csv_v6_0.csv",
        usecols=["B_COUNTRY_ALPHA", "W_WEIGHT", "Q173"])
    n_missing = int((raw["Q173"] < 0).sum())
    assert n_missing > 0, "missing codes really exist in raw"
    raw.loc[raw["Q173"] < 0, "Q173"] = np.nan
    expected = weighted_mean_df(
        pd.DataFrame({"r_q173": raw["Q173"].eq(1).astype(float)
                      .where(raw["Q173"].notna()),
                      "B_COUNTRY_ALPHA": raw["B_COUNTRY_ALPHA"],
                      "W_WEIGHT": raw["W_WEIGHT"]}),
        ["r_q173"], "B_COUNTRY_ALPHA", "W_WEIGHT")
    feat = pd.read_csv(ROOT / "data" / "interim" / "wvs_country_features.csv")
    got = feat.set_index("iso")["r_q173"].reindex(expected.index)
    np.testing.assert_allclose(got.values, expected["r_q173"].values,
                               rtol=1e-6, equal_nan=True)


def test_n_in_expected_range(model_table):
    n = len(model_table)
    assert abs(n - EXPECTED["merged_n"]) <= 5, f"N = {n}, expected ~{EXPECTED['merged_n']}"


def test_base_variant_equals_06():
    """08's base-variant R2 must equal 06's fixed-config combined R2 (within numerical tolerance)."""
    best = json.load(open(ROOT / "tables" / "best_config.json"))
    rob = pd.read_csv(ROOT / "tables" / "robustness.csv")
    base = rob[rob["variant"].str.startswith("1.")].iloc[0]
    # Tolerance 1e-3 accounts for small CV fold ordering differences between 06 and 08 runs
    assert abs(base["R2_combined_mean"]
               - best["repeated_fixed_rf_combined_R2_mean"]) < 1e-3


def test_feature_set_structure(feature_set):
    assert set(feature_set["full"]) | set(feature_set["pruned"]) \
        <= set(feature_set["groups"])
    assert all(g in ("E", "R", "P", "J")
               for g in feature_set["groups"].values())
    assert "p_q189" in feature_set["pruned"]  # pre-declared: Q189 always kept


def test_log_decision_is_idempotent(tmp_path, monkeypatch):
    import vaw_pipeline
    monkeypatch.setattr(vaw_pipeline, "DOCS", tmp_path)
    for _ in range(3):
        vaw_pipeline.log_decision("X", "why", "when")
    text = (tmp_path / "decisions.md").read_text(encoding="utf-8")
    assert text.count("- **X** — why: why — decided: when") == 1
