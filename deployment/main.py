"""
main.py  —  FastAPI prediction API
------------------------------------
Serves Day-1 and Early-Recovery predictions with confidence intervals.

Run locally:  uvicorn deployment.main:app --reload --port 8000
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing   import Optional
from dotenv   import load_dotenv

from fastapi            import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic           import BaseModel, Field, model_validator

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))

# ── Load models ────────────────────────────────────────────────────────────────

def load_model(name: str):
    path = MODELS_DIR / name
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

def load_json(name: str):
    path = MODELS_DIR / name
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)

day1_model    = load_model("fema_best_day1_model.pkl")
early_model   = load_model("fema_best_early_model.pkl")
day1_features = load_json("feature_columns_day1.json")
early_features= load_json("feature_columns_early.json")
incident_cols = load_json("incident_type_cols.json")
pa_cat_cols   = load_json("pa_cat_cols.json")
day1_shap     = load_json("best_day1_shap_importance.json")
early_shap    = load_json("best_early_shap_importance.json")

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="FEMA Disaster Recovery Cost Predictor",
    description="Predicts federal disaster recovery costs using declaration and PA data.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    # Declaration-time features (required for Day-1 model)
    incident_type:          str   = Field(..., example="Hurricane")
    states_affected:        int   = Field(..., ge=1,  example=2)
    counties_affected:      int   = Field(..., ge=1,  example=45)
    incident_begin:         str   = Field(..., example="2024-08-20")
    incident_end:           str   = Field(..., example="2024-09-05")
    declaration_date:       str   = Field(..., example="2024-08-22")
    ih_declared:            int   = Field(..., ge=0, le=1, example=1)
    ia_declared:            int   = Field(..., ge=0, le=1, example=1)
    pa_declared:            int   = Field(..., ge=0, le=1, example=1)
    hm_declared:            int   = Field(..., ge=0, le=1, example=1)
    tribal_request:         int   = Field(0,   ge=0, le=1, example=0)
    fy_declared:            int   = Field(..., example=2024)
    state_cost_encoding:    float = Field(15.0, example=15.0,
                                          description="Log-scale historical median cost for this state. Use 15.0 if unknown.")
    prior_disasters_in_state: int = Field(0, ge=0, example=5)

    # Early-recovery PA features (optional — used if provided)
    project_count:            Optional[int]   = Field(None, ge=0)
    unique_applicants:        Optional[int]   = Field(None, ge=0)
    unique_damage_categories: Optional[int]   = Field(None, ge=0)
    federal_share_ratio:      Optional[float] = Field(None, ge=0, le=1)
    pa_cat_A: Optional[int] = None
    pa_cat_B: Optional[int] = None
    pa_cat_C: Optional[int] = None
    pa_cat_D: Optional[int] = None
    pa_cat_E: Optional[int] = None
    pa_cat_F: Optional[int] = None
    pa_cat_G: Optional[int] = None
    pa_cat_I: Optional[int] = None
    pa_cat_Z: Optional[int] = None

    @model_validator(mode="after")
    def check_dates(self):
        from datetime import datetime
        for field in ["incident_begin", "incident_end", "declaration_date"]:
            try:
                datetime.fromisoformat(getattr(self, field))
            except ValueError:
                raise ValueError(f"{field} must be a valid date (YYYY-MM-DD)")
        return self


class PredictResponse(BaseModel):
    day1_prediction:        str
    day1_prediction_raw:    float
    early_prediction:       Optional[str]
    early_prediction_raw:   Optional[float]
    model_used:             str
    confidence_interval:    dict
    top_cost_drivers:       list
    disclaimer:             str


# ── Feature builder ────────────────────────────────────────────────────────────

def build_feature_vector(req: PredictRequest, feature_cols: list) -> np.ndarray:
    from datetime import datetime

    d_begin  = datetime.fromisoformat(req.incident_begin)
    d_end    = datetime.fromisoformat(req.incident_end)
    d_decl   = datetime.fromisoformat(req.declaration_date)

    duration = max((d_end - d_begin).days, 0)
    lag      = max((d_decl - d_begin).days, 0)
    month    = d_decl.month

    def season(m):
        if m in (12, 1, 2): return "Winter"
        if m in (3, 4, 5):  return "Spring"
        if m in (6, 7, 8):  return "Summer"
        return "Fall"

    s = season(month)

    base = {
        "states_affected":           req.states_affected,
        "counties_affected":         req.counties_affected,
        "incident_duration_days":    duration,
        "declaration_lag_days":      lag,
        "declaration_month":         month,
        "fy_declared":               req.fy_declared,
        "ih_declared":               req.ih_declared,
        "ia_declared":               req.ia_declared,
        "pa_declared":               req.pa_declared,
        "hm_declared":               req.hm_declared,
        "tribal_request":            req.tribal_request,
        "state_cost_encoding":       req.state_cost_encoding,
        "prior_disasters_in_state":  req.prior_disasters_in_state,
        "season_Fall":               int(s == "Fall"),
        "season_Spring":             int(s == "Spring"),
        "season_Summer":             int(s == "Summer"),
        "season_Winter":             int(s == "Winter"),
        # PA features
        "project_count":             req.project_count or 0,
        "unique_applicants":         req.unique_applicants or 0,
        "unique_damage_categories":  req.unique_damage_categories or 0,
        "federal_share_ratio":       req.federal_share_ratio or 0.0,
        "pa_cat_A": req.pa_cat_A or 0,
        "pa_cat_B": req.pa_cat_B or 0,
        "pa_cat_C": req.pa_cat_C or 0,
        "pa_cat_D": req.pa_cat_D or 0,
        "pa_cat_E": req.pa_cat_E or 0,
        "pa_cat_F": req.pa_cat_F or 0,
        "pa_cat_G": req.pa_cat_G or 0,
        "pa_cat_I": req.pa_cat_I or 0,
        "pa_cat_Z": req.pa_cat_Z or 0,
    }

    # Incident type one-hot
    for col in incident_cols:
        key = col.replace("incident_", "").replace("_", " ").replace(" /", "/")
        base[col] = int(req.incident_type == key or
                        col == f"incident_{req.incident_type.replace(' ', '_').replace('/', '_')}")

    return np.array([base.get(c, 0) for c in feature_cols]).reshape(1, -1)


def confidence_interval(log_pred: float, model_name: str) -> dict:
    """
    Approximate 90% confidence interval.
    Based on typical model uncertainty — in production, use quantile regression.
    """
    uncertainty = {"ridge": 1.2, "random_forest": 0.9, "gradient_boosting": 0.85,
                   "xgboost": 0.85, "lightgbm": 0.85}.get(model_name, 0.9)
    low  = np.expm1(log_pred - uncertainty)
    high = np.expm1(log_pred + uncertainty)
    return {
        "low":  f"${max(low, 0):,.0f}",
        "high": f"${high:,.0f}",
        "note": "Approximate 90% interval. For precise intervals, use quantile regression variant.",
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "day1_model_loaded":  day1_model  is not None,
        "early_model_loaded": early_model is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if day1_model is None:
        raise HTTPException(503, "Day-1 model not loaded. Run src/train.py first.")

    # Day-1 prediction
    X_day1    = build_feature_vector(req, day1_features)
    log_day1  = float(day1_model.predict(X_day1)[0])
    pred_day1 = np.expm1(log_day1)

    model_name = type(day1_model).__name__.lower()

    # Early-recovery prediction (only if PA features provided)
    has_pa = req.project_count is not None
    pred_early     = None
    pred_early_raw = None
    model_used     = "day1_only"

    if has_pa and early_model is not None:
        X_early    = build_feature_vector(req, early_features)
        log_early  = float(early_model.predict(X_early)[0])
        pred_early = f"${np.expm1(log_early):,.2f}"
        pred_early_raw = float(np.expm1(log_early))
        model_used = "early_recovery"

    ci           = confidence_interval(log_day1, model_name)
    top_drivers  = list(day1_shap.keys())[:5] if day1_shap else []

    return PredictResponse(
        day1_prediction      = f"${pred_day1:,.2f}",
        day1_prediction_raw  = float(pred_day1),
        early_prediction     = pred_early,
        early_prediction_raw = pred_early_raw,
        model_used           = model_used,
        confidence_interval  = ci,
        top_cost_drivers     = top_drivers,
        disclaimer           = (
            "Predictions are directional estimates only. "
            "Actual costs depend on many factors not captured in this model."
        ),
    )


@app.get("/models/info")
def model_info():
    return {
        "day1_features":   len(day1_features),
        "early_features":  len(early_features),
        "top_day1_drivers":  list(day1_shap.items())[:10] if day1_shap  else [],
        "top_early_drivers": list(early_shap.items())[:10] if early_shap else [],
    }
