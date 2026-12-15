# Credit scoring API

[![CI](https://github.com/anacaballero/credit-scoring-api/actions/workflows/ci.yml/badge.svg)](https://github.com/anacaballero/credit-scoring-api/actions/workflows/ci.yml)

An API that receives the details of a loan application and returns the probability of default and a decision: approve or send to manual review. The model is trained inside the Docker image, so anyone can reproduce it with two commands. Every training run is recorded in MLflow, every change is tested in GitHub Actions, and every prediction is logged so drift in the incoming data can be checked.

## Data

German Credit (Statlog, UCI): 1,000 loan applications, 30 % of them defaulted. It uses the 9-variable version shipped with the `dalex` library, stored in `data/german_credit.csv`.

The `sex` variable is in the data but **is not used by the model**: deciding on credit by sex is discriminatory. It is only used to review the outputs by group.

## Model

| Step | What is done |
| --- | --- |
| Split | 80 % training, 20 % test, stratified by default. |
| Preparation | One-hot encoding of categorical variables and scaling of numeric ones inside a `Pipeline`, so no information leaks from the test set. |
| Comparison | Logistic regression (baseline) against a Random Forest tuned with `GridSearchCV`. Stratified 5-fold cross-validation, ROC AUC metric. |
| Threshold | Chosen on out-of-fold predictions of the training set (best F1 for the default class). The test set is not touched until the end. |
| Evaluation | Once, on the test set. |

Results (generated in `model/metrics.json` when training):

| Metric | Value |
| --- | --- |
| Cross-validated ROC AUC: logistic regression | 0.738 |
| Cross-validated ROC AUC: Random Forest | 0.762 (chosen) |
| Decision threshold | 0.468 |
| Test ROC AUC | 0.786 |
| Test F1 of the default class | 0.606 |
| Test confusion matrix (200 applications) | 47 defaults detected, 13 missed, 48 false alarms |

Review by sex on the test set: 52.5 % of women (61) and 45.3 % of men (139) are sent to review. The actual default rate is 32.8 % and 28.8 %. The difference is larger than the difference in actual default, even though the model does not see sex: other variables, such as age, can act as a proxy. With 61 women in the test set nothing firm can be concluded, but in a real system this would need to be analysed.

## How to run

Docker is required.

```bash
docker build -t credit-scoring-api .
docker run --rm -p 8000:8000 credit-scoring-api
```

Then open http://localhost:8000/docs to try the API from the browser.

![POST /predict in the interactive docs](docs/api.png)

Example call:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"job": 2, "housing": "own", "saving_accounts": "little", "checking_account": "moderate", "credit_amount": 5951, "duration": 48, "purpose": "radio/TV", "age": 22}'
```

Response:

```json
{"default_probability": 0.6468, "decision": "review", "threshold": 0.468, "model": "random_forest", "model_version": "1"}
```

## Tests

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

The tests check that the API responds, that the decision follows the threshold, that it rejects unknown values and missing fields, that sending sex does not change the prediction, and that every prediction is logged. A quality gate fails if a new training run gives a worse model (chosen model below the logistic regression baseline, or test ROC AUC below 0.75). The monitoring tests check that the drift check stays quiet on the training data and flags loans three times larger.

## MLOps

### Continuous integration (GitHub Actions)

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request:

1. **Train and test**: installs the libraries, trains the model, runs the tests and writes the metrics in the run summary.
2. **Docker**: builds the image, starts the API and calls `/health` and `/predict`.

### Experiment tracking and model versioning (MLflow)

`train.py` records each training run in MLflow: parameters, the SHA-256 of the data file, cross-validated and test metrics, the threshold, review rates by sex and the model itself. The logistic regression and the Random Forest are child runs, so they can be compared side by side. The chosen model is registered as a new version of `credit-scoring` in the MLflow model registry, and the API reports that version in `/health` and in every prediction.

Locally, MLflow writes to `mlflow.db` and `mlruns/` (both ignored by git). To browse the runs and versions after training:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://localhost:5000. To use a shared tracking server instead, set `MLFLOW_TRACKING_URI` before training.

### Monitoring

The API appends every prediction (inputs, probability, decision, model version) to `logs/predictions.jsonl`. `monitor.py` compares those inputs with the training data using the Population Stability Index (below 0.10 stable, 0.10 to 0.25 watch, above 0.25 shifted) and compares the share sent to review with the test set. It exits with code 1 if any variable has shifted, so it can run as a scheduled job.

```bash
python monitor.py
```

To keep the log when the API runs in Docker, mount the folder:

```bash
docker run --rm -p 8000:8000 -v ${PWD}/logs:/app/logs credit-scoring-api
```

## Structure

```
data/german_credit.csv     data
train.py                   training, threshold, metrics and MLflow logging
app/main.py                API (FastAPI), with prediction log
monitor.py                 drift check on the prediction log (PSI)
tests/test_api.py          API tests
tests/test_model.py        quality gate on the trained model
tests/test_monitor.py      drift check tests
.github/workflows/ci.yml   GitHub Actions: tests and Docker build
Dockerfile                 image that trains the model and starts the API
docs/api.png               screenshot of the API
```
