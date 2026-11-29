# MLOps Mini Project: Tiffin Relay Delivery Time (Jaipur)

**Group ID**: G077  
**Problem ID**: MP160  
**Batch**: 64  
**Faculty**: Dhananjay Kumar  

---

## 👥 Team Members

| Enrollment No. | Name | GitHub Account | Role |
|---|---|---|---|
| **S24CSEU2318** | Ayush Tiwari | [@ayusht26](https://github.com/ayusht26) | Data & Pipeline Lead |
| **S24CSEU2329** | Harsh Dhiman | [@harshhhhd](https://github.com/harshhhhd) | Model & Tracking Lead |
| **S24CSEU2688** | Deepanshi Pokhriyal | [@ddeepanshii09](https://github.com/ddeepanshii09) | Service & Ops Lead |

---

## 📌 Problem Overview: MP160

- **Client**: Jaipur Dabba Relay Union (Jaipur)
- **Problem Statement**: Predict `delivery_min` (minutes from pick-up to office desk) for relay-based tiffin deliveries across Jaipur routes (Central, Suburb, Old City).
- **Task Type**: Regression
- **Primary Metric**: MAE (Mean Absolute Error, in minutes)

---

## 📁 Repository Structure

```
.
├── README.md                           # Project metadata, team details, instructions
├── GROUP.md                            # Group details and member mappings
├── PROBLEM.md                          # Specific problem requirements and rules
├── STUDENT_HANDBOOK.md                 # Project handbook and submission rubric
├── requirements.txt                    # Pinned library dependencies
├── params.yaml                         # Central pipeline configuration (read with yaml.safe_load)
├── findings.yaml                       # Findings form (root)
├── mlflow.db                           # MLflow tracking database (SQLite)
├── Dockerfile                          # Image mp160-api:1.0
├── .dockerignore
├── .github/workflows/ci.yml            # GitHub Actions: pytest on every push
├── reports/
│   └── findings.yaml                   # Findings report copy
├── .dvc/                               # DVC configuration
├── data/
│   └── raw/
│       ├── train.csv.dvc               # DVC tracked training data
│       ├── later.csv.dvc               # DVC tracked later data
│       └── holdout_features.csv        # Holdout features (tracked in git)
├── src/
│   └── tiffin/
│       ├── __init__.py
│       ├── config.py                   # params.yaml loader
│       ├── utils.py                    # SHA-256 hashing, data loaders
│       ├── data_audit.py               # Stage 1: the 7 data checks
│       ├── clean.py                    # Stage 2: cleaning code
│       ├── model.py                    # Stage 2: model pipeline + MAE
│       ├── train.py                    # Stage 2: MLflow training + registry
│       ├── monitor.py                  # Stage 4: PSI, MAE per group, promotion rule
│       ├── retrain.py                  # Stage 4: drift, retrain v2, decision
│       └── predict.py                  # Stage 4: holdout predictions
├── app/
│   ├── __init__.py
│   ├── main.py                         # Stage 3: FastAPI (/predict, /health)
│   └── logging_config.py               # Stage 3: JSON logging to stdout
├── k8s/
│   ├── deployment.yaml                 # Deployment mp160-api (3 replicas)
│   └── service.yaml                    # Service mp160-svc (80 -> 8000)
├── models/
│   ├── model.joblib                    # Champion model loaded by the API
│   └── model_v2.joblib                 # Retrained v2 model
├── predictions/
│   └── holdout_predictions.csv         # record_id,prediction (250 rows)
└── tests/                              # pytest tests (no CSV files needed)
    ├── test_audit.py
    ├── test_clean.py
    ├── test_model.py
    ├── test_api.py                     # includes FastAPI TestClient tests
    └── test_monitor.py
```

---

## 🛠️ Stage 1: Data Versioning & Anomaly Audit

### 1. Data Version Control (DVC)
Data files are tracked with DVC to avoid storing large CSVs in Git:
- Raw data files are placed under `data/raw/`.
- `data/raw/train.csv` and `data/raw/later.csv` are tracked via `.dvc` pointers (`train.csv.dvc`, `later.csv.dvc`).
- The test features file `data/raw/holdout_features.csv` is committed to git directly.

### 2. The Seven Data Issues Audit
As per the handbook, `train.csv` was analyzed for seven potential data anomalies:
1. **`leaking_column`** (Present): `delivered_min_from_receipt` contains post-delivery receipt records (r ≈ 0.9991 with target, absent from holdout).
2. **`unit_mixup`** (Present): `wait_at_station_min` in the `Central` zone was recorded in seconds instead of minutes (factor = 60).
3. **`sentinel_value`** (Absent): No impossible sentinel values (e.g. -1, -999, 9999) detected.
4. **`duplicate_rows`** (Absent): 0 extra duplicate rows found.
5. **`stuck_sensor`** (Present): `rider_age` is stuck at `33` for 104 consecutive records from `2026-03-08` to `2026-03-29`.
6. **`target_typos`** (Absent): No 10x typo anomalies in `delivery_min`.
7. **`spelling_variants`** (Absent): Text categories in `transport` and `route_zone` match `later.csv` exactly.

Run the audit:
```bash
python -m src.tiffin.data_audit
```

---

## 🧹 Stage 2: Cleaning, MLflow Tracking and Registry, Tests

### 1. Cleaning (`src/tiffin/clean.py`)
`clean_train()` applies the Stage 1 findings, in this order:
1. Drop duplicate rows (none found, kept as a safety step).
2. Drop the leaking column `delivered_min_from_receipt`.
3. Divide `wait_at_station_min` by 60 for `route_zone == "Central"` (seconds back to minutes).
4. Set the stuck `rider_age` readings (value 33, 2026-03-08 to 2026-03-29) to missing. The model pipeline fills them with the median.
5. Sort by date.

All cleaning settings are read from `params.yaml` (`cleaning:` section).

### 2. Model pipeline (`src/tiffin/model.py`)
Numeric columns: median imputation + standard scaling. Text columns (`transport`, `route_zone`): one-hot encoding (unseen categories ignored). Then a scikit-learn regressor.

### 3. MLflow tracking (`src/tiffin/train.py`)
- Tracking store: SQLite file `mlflow.db` in the repository root.
- Three settings are tried: **Ridge**, **RandomForest**, **GradientBoosting** (set in `params.yaml`).
- Every run logs the parameter `data_sha256` (SHA-256 of the original `train.csv`), its hyperparameters, and the metrics `mae_valid` (time-ordered last 20% of train) and `mae_later`.
- Results:

| Run | mae_valid | mae_later |
|---|---|---|
| ridge_a1 | 2.291 | 11.532 |
| rf_100 | 4.501 | 16.923 |
| gbr_200 | 2.894 | 16.087 |

- The best run by `mae_valid` (Ridge) is refit on all cleaned training rows, registered as **version 1** of `mp160-delivery-model`, and given the alias `champion`.

### 4. Tests
`tests/test_clean.py`, `tests/test_model.py` and `tests/test_audit.py` use small synthetic data, so no CSV file is needed.

Run Stage 2:
```bash
pytest -q
python -m src.tiffin.train
```

---

## 🌐 Stage 3: API Service, Docker, CI, Kubernetes, Logging

### 1. FastAPI service (`app/main.py`)
- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes exactly these fields: `distance_km`, `tiffins`, `handovers`, `wait_at_station_min`, `rider_age`, `temp_c`, `transport`, `route_zone`, and returns `{"prediction": <minutes>}`.
- The client's two rules are in the pydantic schema, so bad input gets status **422** and never reaches the model:
  - `temp_c` above 75 is rejected (`le=75`).
  - `distance_km` below 0 is rejected (`ge=0`).
- The model is loaded from `models/model.joblib`.

Run locally:
```bash
uvicorn app.main:app --port 8000
```
Example request:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"distance_km":10,"tiffins":30,"handovers":3,"wait_at_station_min":8.5,"rider_age":35,"temp_c":30,"transport":"scooter","route_zone":"Central"}'
```

### 2. JSON logging (`app/logging_config.py`)
One JSON line per prediction is written to the screen (stdout), never to a file. Personal details (`rider_age`) are not logged.

### 3. Docker
`Dockerfile` uses `python:3.12-slim`, installs `requirements.txt` before copying the code, exposes port 8000 and starts uvicorn on `0.0.0.0:8000`. `.dockerignore` keeps data, MLflow files and tests out of the image.
```bash
docker build -t mp160-api:1.0 .
docker run --rm -p 8000:8000 mp160-api:1.0
```

### 4. GitHub Actions (`.github/workflows/ci.yml`)
Runs on every `push` (and pull request): checks out the code, sets up Python 3.12, installs `requirements.txt` and runs `pytest`. The tests build their own small data, so they need no CSV files.

### 5. Kubernetes (`k8s/`)
| Item | Value |
|---|---|
| Deployment | `mp160-api`, 3 replicas |
| Image | `mp160-api:1.0` |
| Container port | 8000 |
| Service | `mp160-svc`, port 80 forwarding to 8000 |
| Probes | readiness and liveness on `/health` (liveness waits longer) |

The Service selector (`app: mp160-api`) matches the Pod labels.

---

## 📈 Stage 4: Drift, Retraining, Holdout Predictions

Run:
```bash
python -m src.tiffin.retrain
python -m src.tiffin.predict
```

### 1. Drift (PSI, cleaned train vs `later.csv`, 10 bins)

| Column | PSI |
|---|---|
| distance_km | 0.0344 |
| tiffins | 0.0287 |
| handovers | 0.0257 |
| wait_at_station_min | 0.0253 |
| rider_age | 0.0469 |
| **temp_c** | **6.5845** |

**Most drifted column: `temp_c`** (July and August are much hotter than January to June).

### 2. v1 MAE on `later.csv` per `route_zone`

| Zone | MAE (min) |
|---|---|
| Central | 5.541 |
| Suburb | 4.5201 |
| **Old City** | **29.9254** |

**Worst-served group: Old City.**

### 3. Retraining and promotion rule
- `later.csv` is sorted by date. v2 is trained on cleaned `train.csv` plus the **first 70%** of `later.csv`.
- v1 and v2 are compared on the **last 30%** (90 rows).
- The client's rule: promote v2 only if its MAE is **at least 12% lower** than v1's.

| Model | MAE on last 30% |
|---|---|
| v1 | 14.435 |
| v2 | 10.318 |

v2 is 28.5% better, which is above the 12% bar, so the decision is **promote**. v2 is registered as **version 2** and becomes `@champion`. `models/model.joblib` is replaced by v2.

### 4. Holdout predictions
`predictions/holdout_predictions.csv` has the columns `record_id,prediction` and one row for each of the 250 records of `holdout_features.csv`, predicted by the `@champion` model.

### 5. Findings
`findings.yaml` and `reports/findings.yaml` hold the data checks, the MLflow details and the monitoring results.

---

## 🚀 Setup & Installation

```bash
# Clone the repository
git clone https://github.com/ayusht26/MLOps-Mini-Project-Group-G077.git
cd MLOps-Mini-Project-Group-G077

# Install dependencies
pip install -r requirements.txt

# Copy the original train.csv, later.csv and holdout_features.csv into data/raw/
# (they are not stored in Git; train.csv and later.csv are DVC-tracked)

# Run the tests
pytest -q

# Stage 1: data audit
python -m src.tiffin.data_audit

# Stage 2: training and registry (creates mlflow.db and models/model.joblib)
python -m src.tiffin.train

# Stage 4: drift, retraining, decision, then holdout predictions
python -m src.tiffin.retrain
python -m src.tiffin.predict

# Stage 3: run the API
uvicorn app.main:app --port 8000
```

**Note:** run `train` and `retrain` only once. They write to the committed `mlflow.db`. Repeating them creates extra runs and model versions.
