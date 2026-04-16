"""
tests/test_features.py
-----------------------
Tests for feature engineering pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from feature_engineering import engineer_features


def make_sample_df():
    return pd.DataFrame([{
        "disasterNumber":          1500,
        "state":                   "TX",
        "declarationDate":         "2020-06-01T00:00:00Z",
        "incidentType":            "Hurricane",
        "incidentBeginDate":       "2020-05-25T00:00:00Z",
        "incidentEndDate":         "2020-06-01T00:00:00Z",
        "ih_declared":             1,
        "ia_declared":             1,
        "pa_declared":             1,
        "hm_declared":             1,
        "tribal_request":          0,
        "fy_declared":             2020,
        "counties_affected":       30,
        "states_affected":         1,
        "total_recovery_cost":     50_000_000,
        "totalObligatedAmountPa":  30_000_000,
        "totalObligatedAmountHmgp":10_000_000,
        "totalAmountIhpApproved":  10_000_000,
        "project_count":           100,
        "unique_applicants":       15,
        "unique_damage_categories": 4,
        "federal_share_ratio":     0.75,
    }])


def test_engineer_features_runs():
    df = make_sample_df()
    result = engineer_features(df)
    assert len(result) == 1


def test_log_target_created():
    df = make_sample_df()
    result = engineer_features(df)
    assert "log_total_recovery_cost" in result.columns
    assert result["log_total_recovery_cost"].iloc[0] == pytest.approx(np.log1p(50_000_000), rel=1e-3)


def test_no_nan_in_key_features():
    df = make_sample_df()
    result = engineer_features(df)
    key_cols = ["incident_duration_days", "declaration_lag_days", "declaration_month",
                "log_total_recovery_cost"]
    assert result[key_cols].isna().sum().sum() == 0


def test_season_encoded():
    df = make_sample_df()
    result = engineer_features(df)
    season_cols = [c for c in result.columns if c.startswith("season_")]
    assert len(season_cols) > 0
    assert result[season_cols].sum(axis=1).iloc[0] == 1  # exactly one season active


def test_incident_type_encoded():
    df = make_sample_df()
    result = engineer_features(df)
    hurricane_col = "incident_Hurricane"
    assert hurricane_col in result.columns
    assert result[hurricane_col].iloc[0] == 1


def test_pa_cols_filled():
    """Missing PA columns should be filled with 0."""
    df = make_sample_df()
    df = df.drop(columns=["project_count"])
    result = engineer_features(df)
    assert "project_count" in result.columns
    assert result["project_count"].iloc[0] == 0
