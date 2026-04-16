"""
train.py
--------
Trains Day-1 and Early-Recovery models.
Models: Ridge, Random Forest, Gradient Boosting, XGBoost, LightGBM
Logs all experiments to MLflow.
Saves best models to models/

Run: python src/train.py
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from sklearn.linear_model    import Ridge
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics         import r2_score, median_absolute_error
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
import xgboost  as xgb
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import shap

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
FT_CSV    = ROOT / "data" / "ft_eng.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT}/src/mlflow.db"))

# ── Feature sets (imported from feature_engineering) ──────────────────────────
from feature_engineering import DAY1_FEATURES, EARLY_FEATURES, KNOWN_INCIDENT_TYPES, PA_CAT_COLS

TARGET = "log_total_recovery_cost"


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = pd.read_csv(FT_CSV, low_memory=False)
    df = df.sort_values("fy_declared").reset_index(drop=True)
    print(f"📂  Loaded {len(df)} disasters from {FT_CSV}")
    return df


def get_feature_cols(df: pd.DataFrame, feature_set: list) -> list:
    """Return only columns that actually exist in the dataframe."""
    return [c for c in feature_set if c in df.columns]


def evaluate(model, X_test, y_test_log):
    """Return R², Median Absolute Error in dollars."""
    y_pred_log  = model.predict(X_test)
    r2          = r2_score(y_test_log, y_pred_log)
    # Convert back to dollars for MAE
    y_pred_real = np.expm1(y_pred_log)
    y_test_real = np.expm1(y_test_log)
    mae         = median_absolute_error(y_test_real, y_pred_real)
    return r2, mae


def time_series_cv_score(model, X, y, n_splits=5):
    """Cross-validate respecting time order (no data leakage)."""
    tscv   = TimeSeriesSplit(n_splits=n_splits)
    scores = cross_val_score(model, X, y, cv=tscv, scoring="r2")
    return scores.mean(), scores.std()


# ── Models ─────────────────────────────────────────────────────────────────────

def get_models():
    return {
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=10.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=3,
            n_jobs=-1, random_state=42
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42
        ),
        "xgboost": xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            n_jobs=-1, random_state=42, verbosity=0
        ),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbose=-1
        ),
    }


# ── SHAP feature importance ────────────────────────────────────────────────────

def save_shap_importance(model, X, feature_cols: list, name: str):
    """Save top-20 SHAP feature importances to JSON."""
    try:
        if hasattr(model, "named_steps"):  # Pipeline
            m = model.named_steps["model"]
            X_transformed = model.named_steps["scaler"].transform(X)
        else:
            m = model
            X_transformed = X

        explainer = shap.TreeExplainer(m) if hasattr(m, "feature_importances_") \
                    else shap.LinearExplainer(m, X_transformed)
        shap_vals = explainer.shap_values(X_transformed[:200])  # sample for speed
        mean_abs  = np.abs(shap_vals).mean(axis=0)
        importance = dict(sorted(
            zip(feature_cols, mean_abs.tolist()),
            key=lambda x: x[1], reverse=True
        ))
        path = MODELS_DIR / f"{name}_shap_importance.json"
        with open(path, "w") as f:
            json.dump(dict(list(importance.items())[:20]), f, indent=2)
        print(f"  💾  SHAP importance saved to {path.name}")
    except Exception as e:
        print(f"  [WARN] SHAP failed for {name}: {e}")


# ── Train one experiment ───────────────────────────────────────────────────────

def train_experiment(df: pd.DataFrame, feature_set: list, experiment_name: str):
    """Train all models on a feature set and log to MLflow."""
    feature_cols = get_feature_cols(df, feature_set)
    X = df[feature_cols].fillna(0).values
    y = df[TARGET].values

    # 80/20 time-based split
    split  = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n{'='*60}")
    print(f"  Experiment : {experiment_name}")
    print(f"  Features   : {len(feature_cols)}")
    print(f"  Train rows : {len(X_train)}  |  Test rows: {len(X_test)}")
    print(f"{'='*60}")

    mlflow.set_experiment(experiment_name)
    best_r2    = -999
    best_name  = None
    best_model = None

    for name, model in get_models().items():
        with mlflow.start_run(run_name=name):
            print(f"\n  Training {name}...")
            model.fit(X_train, y_train)

            r2, mae = evaluate(model, X_test, y_test)
            cv_mean, cv_std = time_series_cv_score(model, X, y)

            mlflow.log_params({"model": name, "n_features": len(feature_cols),
                               "experiment": experiment_name})
            mlflow.log_metrics({"r2": r2, "mae_dollars": mae,
                                "cv_r2_mean": cv_mean, "cv_r2_std": cv_std})
            mlflow.sklearn.log_model(model, name)

            print(f"    R²={r2:.3f}  |  MAE=${mae:,.0f}  |  CV R²={cv_mean:.3f}±{cv_std:.3f}")

            if r2 > best_r2:
                best_r2    = r2
                best_name  = name
                best_model = model

    print(f"\n  🏆  Best model: {best_name} (R²={best_r2:.3f})")

    # Save best model
    suffix = "day1" if "day1" in experiment_name.lower() else "early"
    model_path = MODELS_DIR / f"fema_best_{suffix}_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"  💾  Saved to {model_path.name}")

    # Save feature columns
    feat_path = MODELS_DIR / f"feature_columns_{suffix}.json"
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f, indent=2)

    # Save SHAP importance
    save_shap_importance(best_model, X_test, feature_cols, f"best_{suffix}")

    return best_model, feature_cols


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    df = load_data()

    # Save incident type and PA category column lists for inference
    incident_cols = [c for c in df.columns if c.startswith("incident_")]
    with open(MODELS_DIR / "incident_type_cols.json", "w") as f:
        json.dump(incident_cols, f, indent=2)

    pa_cat_cols = [c for c in df.columns if c.startswith("pa_cat_")]
    with open(MODELS_DIR / "pa_cat_cols.json", "w") as f:
        json.dump(pa_cat_cols, f, indent=2)

    # Experiment 1: Day-1 model (declaration-time features only)
    train_experiment(df, DAY1_FEATURES, "fema_day1_prediction")

    # Experiment 2: Early-Recovery model (includes PA features)
    train_experiment(df, EARLY_FEATURES, "fema_early_recovery_prediction")

    print("\n✅  Training complete. Models saved to models/")
    print(f"    View MLflow UI: mlflow ui --backend-store-uri {os.getenv('MLFLOW_TRACKING_URI')}")


if __name__ == "__main__":
    main()
