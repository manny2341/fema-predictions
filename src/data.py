"""
data.py
-------
Fetches data from the FEMA OpenFEMA API, validates it,
and merges the three datasets into master.csv.

Run: python src/data.py
"""

import os
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
RAW_DIR     = ROOT / "data" / "raw" / "csv"
MASTER_CSV  = ROOT / "data" / "master.csv"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
DISASTER_MIN = 1239
DISASTER_MAX = 4899
BASE_URL     = "https://www.fema.gov/api/open"
PAGE_SIZE    = 1000


# ── Fetch helpers ──────────────────────────────────────────────────────────────

def fetch_all(endpoint: str, params: dict, label: str) -> pd.DataFrame:
    """
    Paginate through a FEMA OpenFEMA endpoint and return a DataFrame.
    Retries once on failure.
    """
    records = []
    skip    = 0
    params  = {**params, "$top": PAGE_SIZE, "$inlinecount": "allpages"}

    print(f"  Fetching {label}...")
    while True:
        params["$skip"] = skip
        try:
            r = requests.get(endpoint, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"  [WARN] Request failed ({e}), retrying once...")
            time.sleep(3)
            r = requests.get(endpoint, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()

        # FEMA API wraps results in a key matching the last part of the endpoint
        key   = [k for k in data.keys() if k not in ("metadata",)][0]
        batch = data[key]
        if not batch:
            break
        records.extend(batch)
        skip += PAGE_SIZE
        total = data.get("metadata", {}).get("count", "?")
        print(f"    {len(records)} / {total}", end="\r")
        if len(records) >= int(total or 0):
            break

    print(f"  ✅  {label}: {len(records)} rows")
    return pd.DataFrame(records)


def load_or_fetch(csv_path: Path, endpoint: str, params: dict, label: str) -> pd.DataFrame:
    """Load from cache if it exists and is less than 7 days old, else fetch."""
    if csv_path.exists():
        age_days = (time.time() - csv_path.stat().st_mtime) / 86400
        if age_days < 7:
            print(f"  ✅  {label}: loaded from cache ({age_days:.1f} days old)")
            return pd.read_csv(csv_path, low_memory=False)

    df = fetch_all(endpoint, params, label)
    df.to_csv(csv_path, index=False)
    return df


# ── Fetch functions ────────────────────────────────────────────────────────────

def fetch_declarations() -> pd.DataFrame:
    endpoint = f"{BASE_URL}/v2/DisasterDeclarationsSummaries"
    params   = {
        "$filter": f"disasterNumber ge {DISASTER_MIN} and disasterNumber le {DISASTER_MAX}",
        "$select": ",".join([
            "disasterNumber", "state", "declarationDate", "incidentType",
            "incidentBeginDate", "incidentEndDate",
            "ihProgramDeclared", "iaProgramDeclared", "paProgramDeclared", "hmProgramDeclared",
            "tribalRequest", "fyDeclared", "designatedArea",
        ]),
    }
    return load_or_fetch(RAW_DIR / "declarations.csv", endpoint, params, "Declarations")


def fetch_summaries() -> pd.DataFrame:
    endpoint = f"{BASE_URL}/v1/FemaWebDisasterSummaries"
    params   = {
        "$filter": f"disasterNumber ge {DISASTER_MIN} and disasterNumber le {DISASTER_MAX}",
        "$select": ",".join([
            "disasterNumber",
            "totalObligatedAmountPa",
            "totalObligatedAmountHmgp",
            "totalAmountIhpApproved",
            "totalObligatedAmountCatAb",
            "totalObligatedAmountCatC2g",
        ]),
    }
    return load_or_fetch(RAW_DIR / "disaster_summaries.csv", endpoint, params, "Summaries")


def fetch_public_assistance() -> pd.DataFrame:
    endpoint = f"{BASE_URL}/v2/PublicAssistanceFundedProjectsDetails"
    params   = {
        "$filter": f"disasterNumber ge {DISASTER_MIN} and disasterNumber le {DISASTER_MAX}",
        "$select": ",".join([
            "disasterNumber", "applicantId", "damageCategory",
            "federalShareObligated", "totalObligated", "numberOfProjects",
        ]),
    }
    return load_or_fetch(RAW_DIR / "public_assistance.csv", endpoint, params, "Public Assistance")


# ── Aggregate PA data ──────────────────────────────────────────────────────────

def aggregate_pa(pa: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Public Assistance to one row per disaster."""
    pa = pa.copy()
    pa["federalShareObligated"] = pd.to_numeric(pa["federalShareObligated"], errors="coerce").fillna(0)
    pa["totalObligated"]        = pd.to_numeric(pa["totalObligated"],        errors="coerce").fillna(0)
    pa["numberOfProjects"]      = pd.to_numeric(pa["numberOfProjects"],      errors="coerce").fillna(0)

    # Project counts per damage category (A–G, I, Z)
    cat_dummies = pd.get_dummies(pa["damageCategory"], prefix="pa_cat")
    pa = pd.concat([pa, cat_dummies], axis=1)
    cat_cols = [c for c in pa.columns if c.startswith("pa_cat_")]

    agg = {
        "numberOfProjects":       "sum",
        "applicantId":            "nunique",
        "damageCategory":         "nunique",
        "federalShareObligated":  "sum",
        "totalObligated":         "sum",
    }
    for c in cat_cols:
        agg[c] = "sum"

    grouped = pa.groupby("disasterNumber").agg(agg).reset_index()
    grouped.rename(columns={
        "numberOfProjects":      "project_count",
        "applicantId":           "unique_applicants",
        "damageCategory":        "unique_damage_categories",
        "federalShareObligated": "federal_share_obligated",
        "totalObligated":        "pa_total_obligated",
    }, inplace=True)

    # Federal share ratio (how much of PA is federally funded)
    grouped["federal_share_ratio"] = (
        grouped["federal_share_obligated"] /
        grouped["pa_total_obligated"].replace(0, np.nan)
    ).fillna(0).clip(0, 1)

    return grouped


# ── Validate data ──────────────────────────────────────────────────────────────

def validate(master: pd.DataFrame) -> None:
    issues = []
    if master["total_recovery_cost"].isna().sum() > 0:
        issues.append(f"  ⚠️  {master['total_recovery_cost'].isna().sum()} rows missing target variable")
    if master["disasterNumber"].duplicated().sum() > 0:
        issues.append(f"  ⚠️  {master['disasterNumber'].duplicated().sum()} duplicate disaster numbers")
    neg = (master["total_recovery_cost"] < 0).sum()
    if neg > 0:
        issues.append(f"  ⚠️  {neg} rows with negative recovery cost")

    if issues:
        print("\n  Validation warnings:")
        for i in issues:
            print(i)
    else:
        print("  ✅  Validation passed")


# ── Main ───────────────────────────────────────────────────────────────────────

def build_master() -> pd.DataFrame:
    print("\n🔄  Fetching FEMA data...")
    declarations = fetch_declarations()
    summaries    = fetch_summaries()
    pa_raw       = fetch_public_assistance()

    print("\n🔄  Aggregating Public Assistance data...")
    pa_agg = aggregate_pa(pa_raw)

    print("\n🔄  Merging datasets...")

    # Aggregate declarations to one row per disaster
    decl = declarations.copy()
    for col in ["ihProgramDeclared", "iaProgramDeclared", "paProgramDeclared", "hmProgramDeclared", "tribalRequest"]:
        decl[col] = pd.to_numeric(decl[col], errors="coerce").fillna(0)

    decl_agg = decl.groupby("disasterNumber").agg(
        state            = ("state",              "first"),
        declarationDate  = ("declarationDate",    "first"),
        incidentType     = ("incidentType",        "first"),
        incidentBeginDate= ("incidentBeginDate",   "first"),
        incidentEndDate  = ("incidentEndDate",     "first"),
        ih_declared      = ("ihProgramDeclared",   "max"),
        ia_declared      = ("iaProgramDeclared",   "max"),
        pa_declared      = ("paProgramDeclared",   "max"),
        hm_declared      = ("hmProgramDeclared",   "max"),
        tribal_request   = ("tribalRequest",       "max"),
        fy_declared      = ("fyDeclared",          "first"),
        counties_affected= ("designatedArea",      "count"),
        states_affected  = ("state",               "nunique"),
    ).reset_index()

    # Compute target variable
    for col in ["totalObligatedAmountPa", "totalObligatedAmountHmgp", "totalAmountIhpApproved"]:
        summaries[col] = pd.to_numeric(summaries[col], errors="coerce").fillna(0)

    summaries["total_recovery_cost"] = (
        summaries["totalObligatedAmountPa"] +
        summaries["totalObligatedAmountHmgp"] +
        summaries["totalAmountIhpApproved"]
    )

    # Merge
    master = decl_agg.merge(
        summaries[["disasterNumber", "total_recovery_cost",
                   "totalObligatedAmountPa", "totalObligatedAmountHmgp", "totalAmountIhpApproved"]],
        on="disasterNumber", how="inner"
    ).merge(pa_agg, on="disasterNumber", how="left")

    # Drop zero/negative cost disasters (no meaningful recovery data)
    master = master[master["total_recovery_cost"] > 0].reset_index(drop=True)

    print(f"\n  Master dataset: {len(master)} disasters")
    validate(master)

    master.to_csv(MASTER_CSV, index=False)
    print(f"\n✅  Saved to {MASTER_CSV}")
    return master


if __name__ == "__main__":
    build_master()
