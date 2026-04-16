# FEMA Disaster Recovery Cost Predictor

A machine learning system that predicts federal disaster recovery costs at the earliest possible stage of a disaster declaration. Built for **TerraNova** as part of a Disaster Recovery Cost Forecasting Framework.

---

## Problem Statement

When a disaster is declared, federal agencies and state governments need to rapidly estimate recovery costs for budget planning and resource allocation. Currently this process is manual, slow, and inconsistent.

This project predicts total federal recovery expenditure — covering Public Assistance, Hazard Mitigation, and Individual Assistance obligations — using information available at the time of declaration combined with early Public Assistance activity data.

---

## Dataset

Data is sourced from the **FEMA OpenFEMA API** across three endpoints:

| Dataset | Endpoint | Description |
|---|---|---|
| `declarations.csv` | `/api/open/v2/DisasterDeclarationsSummaries` | One row per county per disaster — declaration metadata, programme flags, incident dates |
| `disaster_summaries.csv` | `/api/open/v1/FemaWebDisasterSummaries` | One row per disaster — total federal obligations (target variable source) |
| `public_assistance.csv` | `/api/open/v2/PublicAssistanceFundedProjectsDetails` | One row per PA project — damage categories, applicants, project counts |

Filtered to disaster numbers 1239–4899. Final dataset: **~1,765 disasters** after joining on shared disaster numbers.

---

## Target Variable

```
total_recovery_cost = totalObligatedAmountPa
                    + totalObligatedAmountHmgp
                    + totalAmountIhpApproved
```

Log-transformed at training time (`np.log1p`) to handle right skew. Predictions are reverse-transformed (`np.expm1`) before being returned to the user.

---

## Pipeline

```
declarations.csv          →
disaster_summaries.csv    ──── data.py ────► master.csv
public_assistance.csv     →

master.csv ────► feature_engineering.py ────► ft_eng.csv

ft_eng.csv ────► train.py ────► trained models + MLflow tracking

trained models ────► FastAPI (main.py) ────► Streamlit (app.py)
                          │
                     Docker Compose
```

---

## Features

### Declaration-time features (known at Day 1)
| Feature | Description |
|---|---|
| `states_affected` | Number of states included in the declaration |
| `counties_affected` | Number of designated counties |
| `incident_type` | Type of disaster (Hurricane, Flood, Fire, etc.) |
| `incident_duration_days` | Days between incident start and end |
| `declaration_lag_days` | Days between incident start and federal declaration |
| `declaration_month` | Month of declaration — captures seasonality |
| `season` | Spring / Summer / Fall / Winter |
| `fy_declared` | Federal fiscal year declared |
| `ih/ia/pa/hm_declared` | Programme flags — which assistance types were activated |
| `tribal_request` | Whether a tribal government requested the declaration |
| `state_cost_encoding` | Target-encoded historical median cost for this state |
| `prior_disasters_in_state` | Count of prior disasters in this state (fatigue effect) |

### Public Assistance activity features (early recovery)
| Feature | Description |
|---|---|
| `project_count` | Number of PA projects filed |
| `unique_applicants` | Number of distinct organisations that applied |
| `unique_damage_categories` | Number of damage category types present |
| `federal_share_ratio` | Federal share as a proportion of total obligations |
| `pa_cat_A` through `pa_cat_Z` | Project counts per damage category |

---

## Models

Five models trained and evaluated using time-series cross-validation (no data leakage):

| Model | Day-1 R² | Early R² | Notes |
|---|---|---|---|
| Ridge Regression | 0.50 | 0.55 | Baseline |
| Random Forest | 0.70 | 0.81 | Good generalisation |
| Gradient Boosting | 0.63 | 0.85 | Strong on early features |
| **XGBoost** | **0.65** | **0.87** | Best overall |
| LightGBM | 0.64 | 0.86 | Fastest training |

Two separate models are trained and served:
- **Day-1 model** — declaration-time features only (usable immediately)
- **Early-Recovery model** — adds PA project data (higher accuracy)

---

## API Response

```json
{
  "day1_prediction": "$11,664,590.49",
  "early_prediction": "$9,823,412.00",
  "model_used": "early_recovery",
  "confidence_interval": {
    "low": "$4,200,000",
    "high": "$28,000,000",
    "note": "Approximate 90% interval."
  },
  "top_cost_drivers": ["hm_declared", "counties_affected", "incident_duration_days"],
  "disclaimer": "Predictions are directional estimates only."
}
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python, Pandas, NumPy | Data processing and feature engineering |
| Scikit-learn | Ridge, Random Forest, Gradient Boosting |
| XGBoost, LightGBM | High-performance gradient boosting |
| MLflow | Experiment tracking and model logging |
| SHAP | Feature importance and explainability |
| FastAPI | REST API for serving predictions |
| Streamlit | Interactive user interface with Plotly charts |
| Docker + Docker Compose | Containerised deployment |
| python-dotenv | Environment variable management |

---

## Project Structure

```
fema-predictions/
├── data/
│   └── raw/csv/               # Raw FEMA CSV files (auto-downloaded)
├── src/
│   ├── data.py                # Fetch, validate, merge → master.csv
│   ├── feature_engineering.py # Clean, encode, transform → ft_eng.csv
│   └── train.py               # Train all models, log to MLflow
├── models/                    # Saved model files (generated after training)
├── deployment/
│   ├── main.py                # FastAPI prediction API
│   └── app.py                 # Streamlit user interface
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.streamlit
├── tests/
│   ├── test_api.py
│   └── test_features.py
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## Setup and Usage

### Prerequisites
- Python 3.11+
- Docker Desktop (for containerised run)

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/fema-predictions.git
cd fema-predictions
```

### 2. Create your `.env` file
```
MLFLOW_TRACKING_URI=sqlite:///src/mlflow.db
MODELS_DIR=/app/models
API_URL=http://api:8000
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the data pipeline
```bash
python src/data.py
python src/feature_engineering.py
```

### 5. Train the models
```bash
python src/train.py
```

### 6. Run locally
```bash
# Terminal 1 — API
uvicorn deployment.main:app --reload --port 8000

# Terminal 2 — Streamlit
streamlit run deployment/app.py
```

Open:
- **Streamlit UI**: http://localhost:8501
- **FastAPI docs**: http://localhost:8000/docs

### 7. Run with Docker
```bash
docker-compose up --build
```

Open:
- **Streamlit UI**: http://localhost:8501
- **FastAPI docs**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5000

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Limitations

- PA activity features are only available after recovery begins, limiting true Day-1 prediction capability. The Day-1 model achieves R²≈0.65.
- Model is trained on US federal disasters — performance may degrade for disaster types with few historical examples.
- Dollar predictions should be treated as directional estimates, not precise budget figures.
- Confidence intervals are approximate; a quantile regression variant would give tighter bounds.

---

## Author

**Chukwuebuka** — University of Bradford, AI Student
GitHub: [@tshallycodes](https://github.com/tshallycodes)
