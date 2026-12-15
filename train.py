"""Train the credit scoring model and save it to model/model.joblib.

Steps:
1. Load data/german_credit.csv and build the target: default = 1 when risk == 0.
2. Hold out 20 % of the clients as a test set (stratified).
3. Compare a logistic regression baseline with a random forest tuned by
   GridSearchCV, using 5-fold stratified cross-validation and ROC AUC.
4. Choose the decision threshold on out-of-fold predictions of the training
   set (best F1 for the default class), so the test set is never touched.
5. Evaluate once on the test set and save the model, threshold and metrics.
6. Record the run in MLflow (parameters, metrics, the data's fingerprint and
   the model) and register the model as a new version of "credit-scoring".

MLflow writes to mlflow.db and mlruns/ in this folder, unless the
MLFLOW_TRACKING_URI environment variable points somewhere else.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "german_credit.csv"
MODEL_DIR = ROOT / "model"
SEED = 42
EXPERIMENT = "credit-scoring"
REGISTERED_MODEL = "credit-scoring"

# "sex" is in the data but is NOT used as an input: deciding credit by sex is
# discrimination. It is kept only to check the model's outputs by group.
CATEGORICAL = ["job", "housing", "saving_accounts", "checking_account", "purpose"]
NUMERIC = ["credit_amount", "duration", "age"]
FEATURES = CATEGORICAL + NUMERIC


def build_preprocessing() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def setup_mlflow() -> None:
    """Local tracking by default: a SQLite file for runs and the model registry,
    and the mlruns/ folder for the saved files (models, metrics.json)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def main() -> None:
    setup_mlflow()
    data_sha256 = hashlib.sha256(DATA.read_bytes()).hexdigest()
    df = pd.read_csv(DATA)
    df["default"] = (df["risk"] == 0).astype(int)

    X = df[FEATURES]
    y = df["default"]
    X_train, X_test, y_train, y_test, sex_train, sex_test = train_test_split(
        X, y, df["sex"], test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Baseline: logistic regression.
    logreg = Pipeline(
        [
            ("prep", build_preprocessing()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )
    logreg_auc = cross_val_score(logreg, X_train, y_train, cv=cv, scoring="roc_auc")

    # Random forest tuned with GridSearchCV.
    forest = Pipeline(
        [
            ("prep", build_preprocessing()),
            ("model", RandomForestClassifier(class_weight="balanced", random_state=SEED)),
        ]
    )
    grid = GridSearchCV(
        forest,
        param_grid={
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 5, 10],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    candidates = {
        "logistic_regression": (logreg, float(logreg_auc.mean())),
        "random_forest": (grid.best_estimator_, float(grid.best_score_)),
    }
    best_name = max(candidates, key=lambda name: candidates[name][1])
    best_model = candidates[best_name][0]

    # Threshold from out-of-fold probabilities on the training set only.
    oof_proba = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    threshold = float(thresholds[int(np.argmax(f1))])

    # Final fit on the whole training set, single evaluation on the test set.
    best_model.fit(X_train, y_train)
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

    # Outputs by sex (not an input): share of applicants sent to review.
    review_rate_by_sex = (
        pd.Series(test_pred, index=sex_test.index).groupby(sex_test).mean().round(3).to_dict()
    )

    metrics = {
        "rows": int(len(df)),
        "default_rate": round(float(y.mean()), 3),
        "cv_roc_auc": {name: round(score, 3) for name, (_, score) in candidates.items()},
        "random_forest_best_params": grid.best_params_,
        "chosen_model": best_name,
        "threshold": round(threshold, 3),
        "test": {
            "roc_auc": round(float(roc_auc_score(y_test, test_proba)), 3),
            "f1_default": round(float(f1_score(y_test, test_pred)), 3),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "review_rate_by_sex": review_rate_by_sex,
    }

    model_version = log_to_mlflow(
        metrics, grid, best_model, X_train, data_sha256, candidates
    )
    metrics["model_version"] = model_version

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_model,
            "threshold": threshold,
            "model_name": best_name,
            "model_version": model_version,
            "features": FEATURES,
        },
        MODEL_DIR / "model.joblib",
    )
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def log_to_mlflow(metrics, grid, best_model, X_train, data_sha256, candidates) -> str:
    """One parent run per training, with a child run for each candidate model.
    Returns the version number the model registry gave to the chosen model."""
    with mlflow.start_run(run_name="train") as run:
        mlflow.set_tag("chosen_model", metrics["chosen_model"])
        mlflow.log_params(
            {
                "data_file": DATA.name,
                "data_sha256": data_sha256,
                "rows": metrics["rows"],
                "features": ",".join(FEATURES),
                "test_size": 0.2,
                "cv_folds": 5,
                "seed": SEED,
                "chosen_model": metrics["chosen_model"],
            }
        )

        # One child run per candidate, so the MLflow UI can compare them side by side.
        for name, (_, cv_auc) in candidates.items():
            with mlflow.start_run(run_name=name, nested=True):
                if name == "random_forest":
                    mlflow.log_params(grid.best_params_)
                mlflow.log_metric("cv_roc_auc", cv_auc)

        cm = metrics["test"]["confusion_matrix"]
        mlflow.log_metrics(
            {
                "cv_roc_auc": candidates[metrics["chosen_model"]][1],
                "threshold": metrics["threshold"],
                "test_roc_auc": metrics["test"]["roc_auc"],
                "test_f1_default": metrics["test"]["f1_default"],
                "test_tp": cm["tp"],
                "test_fp": cm["fp"],
                "test_fn": cm["fn"],
                "test_tn": cm["tn"],
                **{f"review_rate_{sex}": rate for sex, rate in metrics["review_rate_by_sex"].items()},
            }
        )
        mlflow.log_dict(metrics, "metrics.json")

        example = X_train.head(5)
        info = mlflow.sklearn.log_model(
            best_model,
            name="model",
            signature=infer_signature(example, best_model.predict_proba(example)),
            input_example=example,
            registered_model_name=REGISTERED_MODEL,
            # MLflow saves scikit-learn models with skops, which refuses tree
            # objects unless told they are trusted. This model was trained here.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        version = str(info.registered_model_version)
        mlflow.set_tag("model_version", version)
        print(f"MLflow run {run.info.run_id}: registered {REGISTERED_MODEL} version {version}")
    return version


if __name__ == "__main__":
    main()
