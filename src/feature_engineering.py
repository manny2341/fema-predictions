"""
feature_engineering.py
-----------------------
Reads master.csv and produces ft_eng.csv with improved features.
Includes both Day-1 features and Early-Recovery features.

Run: python src/feature_engineering.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
MASTER_CSV = ROOT / "data" / "master.csv"
FT_CSV     = ROOT / "data" / "ft_eng.csv"


# ── Date helpers ───────────────────────────────────────────────────────────────

def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["declarationDate", "incidentBeginDate", "incidentEndDate"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["incident_duration_days"] = (
        (df["incidentEndDate"] - df["incidentBeginDate"]).dt.days
        .clip(lower=0).fillna(0)
    )
    df["declaration_lag_days"] = (
        (df["declarationDate"] - df["incidentBeginDate"]).dt.days
        .clip(lower=0).fillna(0)
    )
    df["declaration_month"] = df["declarationDate"].dt.month.fillna(0).astype(int)

    # Season (better than raw month for the model)
    def month_to_season(m):
        if m in (12, 1, 2):  return "Winter"
        if m in (3, 4, 5):   return "Spring"
        if m in (6, 7, 8):   return "Summer"
        return "Fall"

    df["season"] = df["declaration_month"].apply(month_to_season)
    return df


# ── Incident type ──────────────────────────────────────────────────────────────

KNOWN_INCIDENT_TYPES = [
    "Hurricane", "Flood", "Fire", "Tornado", "Severe Storm",
    "Earthquake", "Snow", "Drought", "Typhoon", "Coastal Storm",
    "Freezing", "Mud/Landslide", "Volcanic Eruption", "Other",
]

def encode_incident_type(df: pd.DataFrame) -> pd.DataFrame:
    df["incidentType"] = df["incidentType"].fillna("Other")
    # Group rare types into "Other"
    df["incidentType"] = df["incidentType"].apply(
        lambda x: x if x in KNOWN_INCIDENT_TYPES else "Other"
    )
    dummies = pd.get_dummies(df["incidentType"], prefix="incident")
    return pd.concat([df, dummies], axis=1)


# ── State encoding ─────────────────────────────────────────────────────────────

def encode_state(df: pd.DataFrame) -> pd.DataFrame:
    """Target-encode state by median log recovery cost."""
    log_cost = np.log1p(df["total_recovery_cost"])
    state_median = log_cost.groupby(df["state"]).transform("median")
    df["state_cost_encoding"] = state_median
    return df


# ── Repeat disaster feature ────────────────────────────────────────────────────

def add_repeat_disaster(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many prior disasters affected this state (disaster fatigue)."""
    df = df.sort_values("declarationDate").reset_index(drop=True)
    df["prior_disasters_in_state"] = df.groupby("state").cumcount()
    return df


# ── PA category columns ────────────────────────────────────────────────────────

PA_CAT_COLS = [f"pa_cat_{c}" for c in list("ABCDEFG") + ["I", "Z"]]

def fill_pa_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing PA features with 0 (disasters with no PA data)."""
    for col in PA_CAT_COLS:
        if col not in df.columns:
            df[col] = 0
        else:
            df[col] = df[col].fillna(0)

    for col in ["project_count", "unique_applicants", "unique_damage_categories",
                "federal_share_ratio", "pa_total_obligated"]:
        if col not in df.columns:
            df[col] = 0
        else:
            df[col] = df[col].fillna(0)

    return df


# ── Target variable ────────────────────────────────────────────────────────────

def add_log_target(df: pd.DataFrame) -> pd.DataFrame:
    df["log_total_recovery_cost"] = np.log1p(df["total_recovery_cost"])
    return df


# ── Feature sets ───────────────────────────────────────────────────────────────

# Available on Day 1 (at declaration time)
DAY1_FEATURES = [
    "states_affected", "counties_affected",
    "incident_duration_days", "declaration_lag_days",
    "declaration_month", "fy_declared",
    "ih_declared", "ia_declared", "pa_declared", "hm_declared",
    "tribal_request",
    "state_cost_encoding",
    "prior_disasters_in_state",
] + [f"incident_{t.replace('/', '_').replace(' ', '_')}" for t in KNOWN_INCIDENT_TYPES] \
  + ["season_Fall", "season_Spring", "season_Summer", "season_Winter"]

# Available after early recovery begins
EARLY_FEATURES = DAY1_FEATURES + [
    "project_count", "unique_applicants", "unique_damage_categories",
    "federal_share_ratio",
] + PA_CAT_COLS


# ── Main ───────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame = None) -> pd.DataFrame:
    if df is None:
        print(f"📂  Loading {MASTER_CSV}...")
        df = pd.read_csv(MASTER_CSV, low_memory=False)

    print(f"  Input shape: {df.shape}")

    df = parse_dates(df)
    df = add_time_features(df)
    df = encode_incident_type(df)
    df = encode_state(df)
    df = add_repeat_disaster(df)
    df = fill_pa_features(df)
    df = add_log_target(df)

    # One-hot encode season
    season_dummies = pd.get_dummies(df["season"], prefix="season")
    df = pd.concat([df, season_dummies], axis=1)

    # Ensure all expected season cols exist
    for col in ["season_Fall", "season_Spring", "season_Summer", "season_Winter"]:
        if col not in df.columns:
            df[col] = 0

    # Ensure all incident type dummies exist
    for t in KNOWN_INCIDENT_TYPES:
        col = f"incident_{t.replace('/', '_').replace(' ', '_')}"
        if col not in df.columns:
            df[col] = 0

    # Cast binary flags
    for col in ["ih_declared", "ia_declared", "pa_declared", "hm_declared", "tribal_request"]:
        df[col] = df[col].fillna(0).astype(int)

    df["fy_declared"] = pd.to_numeric(df["fy_declared"], errors="coerce").fillna(0).astype(int)

    df.to_csv(FT_CSV, index=False)
    print(f"  Output shape: {df.shape}")
    print(f"✅  Saved to {FT_CSV}")
    return df


if __name__ == "__main__":
    engineer_features()
