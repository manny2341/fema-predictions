"""
tests/test_api.py
-----------------
Tests for the FastAPI prediction endpoint.
Run: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.main import app

client = TestClient(app)

SAMPLE_REQUEST = {
    "incident_type":           "Hurricane",
    "states_affected":         2,
    "counties_affected":       45,
    "incident_begin":          "2024-08-20",
    "incident_end":            "2024-09-05",
    "declaration_date":        "2024-08-22",
    "ih_declared":             1,
    "ia_declared":             1,
    "pa_declared":             1,
    "hm_declared":             1,
    "tribal_request":          0,
    "fy_declared":             2024,
    "state_cost_encoding":     15.0,
    "prior_disasters_in_state": 5,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_day1_only():
    """Day-1 prediction without PA data."""
    r = client.post("/predict", json=SAMPLE_REQUEST)
    assert r.status_code == 200
    data = r.json()
    assert "day1_prediction" in data
    assert data["day1_prediction"].startswith("$")
    assert data["model_used"] in ("day1_only", "early_recovery")
    assert "confidence_interval" in data
    assert "top_cost_drivers" in data


def test_predict_with_pa_features():
    """Early-recovery prediction with PA data."""
    payload = {**SAMPLE_REQUEST,
               "project_count": 150, "unique_applicants": 20,
               "unique_damage_categories": 4, "federal_share_ratio": 0.75,
               "pa_cat_A": 30, "pa_cat_B": 50}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["early_prediction"] is not None or data["model_used"] == "day1_only"


def test_predict_invalid_date():
    payload = {**SAMPLE_REQUEST, "incident_begin": "not-a-date"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


def test_predict_negative_counties():
    payload = {**SAMPLE_REQUEST, "counties_affected": -1}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


def test_prediction_is_positive():
    """Prediction should always be a positive dollar amount."""
    r = client.post("/predict", json=SAMPLE_REQUEST)
    assert r.status_code == 200
    raw = r.json()["day1_prediction_raw"]
    assert raw > 0


def test_model_info():
    r = client.get("/models/info")
    assert r.status_code == 200
