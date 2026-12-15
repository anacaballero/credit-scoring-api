"""Train the credit scoring model and save it to model/model.joblib.

Steps:
1. Load data/german_credit.csv and build the target: default = 1 when risk == 0.
2. Hold out 20 % of the clients as a test set (stratified).
3. Compare a logistic regression baseline with a random forest tuned by
   GridSearchCV, using 5-fold stratified cross-validation and ROC AUC.
4. Choose the decision threshold on out-of-fold predictions of the training
   set (best F1 for the default class), so the test set is never touched.
5. Evaluate once on the test set and save the model, threshold and metrics.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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


def main() -> None:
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

    # Random forest tuned with GridSearchCV, as in the 2019 test.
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

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"pipeline": best_model, "threshold": threshold, "model_name": best_name, "features": FEATURES},
        MODEL_DIR / "model.joblib",
    )
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
