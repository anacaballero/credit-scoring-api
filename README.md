# Credit scoring API

An API that receives the details of a loan application and returns the probability of default and a decision: approve or send to manual review. The model is trained inside the Docker image, so anyone can reproduce it with two commands.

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
{"default_probability": 0.6468, "decision": "review", "threshold": 0.468, "model": "random_forest"}
```

## Tests

```bash
pip install -r requirements-dev.txt
python train.py
python -m pytest
```

The tests check that the API responds, that the decision follows the threshold, that it rejects unknown values and missing fields, and that sending sex does not change the prediction.

## Structure

```
data/german_credit.csv   data
train.py                 training, threshold and metrics
app/main.py              API (FastAPI)
tests/test_api.py        API tests
Dockerfile               image that trains the model and starts the API
docs/api.png             screenshot of the API
```
