# ModelOps Lab

Production-oriented machine learning platform for tabular binary classification (fraud detection).

## Overview

ModelOps Lab implements an end-to-end ML engineering platform covering:

**data → features → experimentation → training → evaluation → model registry → deployment → inference → monitoring → drift detection → retraining → validation**

Built with Python 3.12+, PyTorch, LightGBM, XGBoost, MLflow, FastAPI, PostgreSQL, Prometheus, Grafana, and Optuna.

## Quick Start

```bash
# Install dependencies
uv sync --all-extras

# Copy environment config
cp .env.example .env

# Validate and prepare data
modelops data validate
modelops data prepare

# Train a model
modelops train configs/lightgbm/baseline.yaml

# Run all baseline experiments
python scripts/run_experiments.py

# Register and promote model
modelops model register <run_id> --version 1.0.0
modelops model promote 1.0.0 --stage validation
modelops model promote 1.0.0 --stage staging
modelops model promote 1.0.0 --stage production

# Start inference service
modelops serve

# Check drift
modelops drift check

# Create retraining candidate
modelops retrain
```

## Docker Compose

```bash
docker compose up -d
```

Services:
- **Inference API**: http://localhost:8000
- **Platform API**: http://localhost:8080
- **MLflow**: http://localhost:5000
- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090

## CLI Commands

| Command | Description |
|---------|-------------|
| `modelops data validate` | Validate dataset |
| `modelops data prepare` | Run data pipeline |
| `modelops train <config>` | Train model |
| `modelops experiment run <config>` | Run experiment |
| `modelops experiment list` | List experiments |
| `modelops experiment compare EXP1 EXP2` | Compare experiments |
| `modelops experiment hpo <config>` | Hyperparameter optimization |
| `modelops model register <run_id>` | Register model |
| `modelops model promote <version>` | Promote model stage |
| `modelops model rollback` | Rollback production |
| `modelops serve` | Start inference service |
| `modelops drift check` | Check data drift |
| `modelops retrain` | Create retraining candidate |
| `modelops batch <input>` | Batch inference |

## Architecture

![ModelOps Lab Architecture](docs/diagrams/architecture.svg)

> **Colour key:** blue = client or entry point · violet = service or compute · green = database · orange = cache, queue or stream · red = security, policy or failure · cyan = observability · pink dashed = external or third-party · amber = data. Solid arrows are synchronous calls, dashed arrows are async or telemetry, and the numbers follow the main data flow.

**Data flow**

1. OpenML 1597 (284,807 transactions, 29 features) is split 70/15/15 with stratification and schema checks.
2. The feature preprocessor is fit on the training split only (quantile clip, top-5 interactions, `RobustScaler`).
3. The training pipeline fits LogReg, LightGBM, XGBoost and a PyTorch MLP.
4. Optuna tunes hyperparameters on validation PR-AUC (`MedianPruner`).
5. Evaluation picks the validation F1 threshold and reports paired bootstrap confidence intervals and calibration.
6. The model registry moves a model through dev, validation, staging and production, with rollback.
7. The shared inference engine loads the artifact, `preprocessor.joblib` and the threshold.
8. FastAPI serves `/predict`, `/predict/batch` and `/metrics`.
9. The batch inference CLI uses the same engine.
10. The drift detector compares data with PSI (> 0.2) and a two-sample KS test (p < 0.05).
11. The monitoring store records events and alerts on a PR-AUC drop above 10%.
12. The retraining pipeline accepts a candidate with PR-AUC of at least 0.95 × production, behind a manual gate.

MLflow records params, metrics, environment and artifacts, and the lineage tracker records data and feature hashes, commit and `run_id` (both from training, unnumbered). Prometheus scrapes the inference API and feeds Grafana (dashed).

![Registry Lifecycle & Benchmark](docs/diagrams/lifecycle-and-retraining.svg)

> **How to read it:** solid arrows with numbers are the main path, dashed grey arrows are async or back-transitions, and red dashed arrows lead to a failed end state.

**Registry lifecycle**

1. `model register` creates a model in `Development` with its artifacts, config and metrics.
2. `validation_passed = true` moves it to `Validation`.
3. PR-AUC of at least 0.50 moves it to `Staging`.
4. From `Staging`, a validated model with PR-AUC of at least 0.50 moves to `Production` and archives the previous production model.
5. A rollback restores the latest archived model to `Production`.

Dashed grey arrows: `Validation` and `Staging` can move back a stage, and any stage can move to `Archived` (a `Production` model when it is replaced or rolled back).


See [docs/architecture.md](docs/architecture.md) and [docs/engineering-faq.md](docs/engineering-faq.md) for detailed architecture documentation.

## Dataset

Uses **Credit Card Fraud Detection** from OpenML (dataset 1597) as an imbalanced binary classification problem. The dataset adapter interface supports plugging in additional datasets.

## Models

- Logistic Regression (baseline)
- LightGBM
- XGBoost
- PyTorch MLP

## Verified Experiment Results

Tracked test-set evaluation on OpenML 1597 (`284,807` transactions, stratified `70/15/15` split, `0.173%` positive class rate) is recorded in [experiments/reports/EXPERIMENT_REPORT.md](experiments/reports/EXPERIMENT_REPORT.md):

| Model | Test PR-AUC | F1 | Precision | Recall | Training Time |
| --- | --- | --- | --- | --- | --- |
| **XGBoost** | **0.8303** | 0.8244 | 0.9474 | 0.7297 | 9.5s |
| Logistic Regression | 0.7943 | 0.7682 | 0.7532 | 0.7838 | 1.0s |
| PyTorch MLP | 0.7473 | **0.8345** | 0.8923 | 0.7838 | 483.0s |
| LightGBM (interactions) | 0.6774 | 0.8031 | **0.9623** | 0.6892 | 10.4s |
| LightGBM (baseline) | 0.0887 | 0.1886 | 0.1065 | **0.8243** | 5.8s |

## Testing

```bash
uv run pytest tests/ -v
uv run ruff check packages apps tests
uv run mypy packages apps
```

## Documentation

- [Architecture](docs/architecture.md)
- [Engineering FAQ](docs/engineering-faq.md)
- [Data Pipeline](docs/data.md)
- [Experiments](docs/experiments.md)
- [Model Lifecycle](docs/model-lifecycle.md)
- [Monitoring](docs/monitoring.md)
- [Drift Detection](docs/drift.md)
- [Deployment](docs/deployment.md)
- [Reproducibility](docs/reproducibility.md)

## License

MIT
