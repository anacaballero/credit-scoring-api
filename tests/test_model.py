"""Quality gate: CI fails if a new training run produces a worse model."""

import json
from pathlib import Path

METRICS = json.loads((Path(__file__).resolve().parent.parent / "model" / "metrics.json").read_text())


def test_chosen_model_beats_baseline():
    cv = METRICS["cv_roc_auc"]
    assert cv[METRICS["chosen_model"]] >= cv["logistic_regression"]


def test_test_auc_above_minimum():
    assert METRICS["test"]["roc_auc"] >= 0.75


def test_model_is_registered():
    assert METRICS["model_version"]
