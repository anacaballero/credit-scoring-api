"""Check whether the applications the API receives still look like the training data.

Reads the prediction log written by the API (logs/predictions.jsonl) and compares
each input variable with data/german_credit.csv using the Population Stability
Index (PSI):

    PSI = sum over bins of (live share - reference share) * ln(live share / reference share)

Bins are the reference deciles for numeric variables and the categories for
categorical ones. Usual reading: below 0.10 stable, 0.10 to 0.25 worth watching,
above 0.25 the data has shifted and the model should be reviewed.

It also compares the share of applications sent to review with the share on the
test set when the model was trained (model/metrics.json).

Exit code 1 if any variable is above 0.25, so it can run as a scheduled check.

Usage:
    python monitor.py
    python monitor.py --log path/to/predictions.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "data" / "german_credit.csv"
METRICS = ROOT / "model" / "metrics.json"
DEFAULT_LOG = ROOT / "logs" / "predictions.jsonl"

CATEGORICAL = ["job", "housing", "saving_accounts", "checking_account", "purpose"]
NUMERIC = ["credit_amount", "duration", "age"]
WATCH, ALERT = 0.10, 0.25
MIN_ROWS = 100
EPS = 1e-4  # avoids log(0) when a bin is empty


def psi(reference_shares: np.ndarray, live_shares: np.ndarray) -> float:
    ref = np.clip(reference_shares, EPS, None)
    live = np.clip(live_shares, EPS, None)
    return float(np.sum((live - ref) * np.log(live / ref)))


def numeric_psi(reference: pd.Series, live: pd.Series) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(reference, bins=edges)[0]
    live_counts = np.histogram(live, bins=edges)[0]
    return psi(ref_counts / ref_counts.sum(), live_counts / live_counts.sum())


def categorical_psi(reference: pd.Series, live: pd.Series) -> float:
    categories = sorted(set(reference.astype(str)) | set(live.astype(str)))
    ref_shares = reference.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
    live_shares = live.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
    return psi(ref_shares.to_numpy(), live_shares.to_numpy())


def drift_report(reference: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in NUMERIC + CATEGORICAL:
        if column in NUMERIC:
            value = numeric_psi(reference[column], live[column])
        else:
            value = categorical_psi(reference[column], live[column])
        status = "shifted" if value > ALERT else "watch" if value > WATCH else "stable"
        rows.append({"variable": column, "psi": round(value, 3), "status": status})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="prediction log (JSON lines)")
    args = parser.parse_args()

    if not args.log.exists():
        print(f"No prediction log at {args.log}. Call the API first.")
        return 0

    live = pd.read_json(args.log, lines=True)
    reference = pd.read_csv(REFERENCE)
    print(f"Predictions in the log: {len(live)} (reference: {len(reference)} training applications)")
    if len(live) < MIN_ROWS:
        print(f"Fewer than {MIN_ROWS} predictions: the PSI values below are not reliable yet.")

    report = drift_report(reference, live)
    print(report.to_string(index=False))

    live_review = (live["decision"] == "review").mean()
    print(f"\nSent to review: {live_review:.1%} of logged applications", end="")
    if METRICS.exists():
        cm = json.loads(METRICS.read_text())["test"]["confusion_matrix"]
        expected = (cm["tp"] + cm["fp"]) / sum(cm.values())
        print(f" (test set at training time: {expected:.1%})")
    else:
        print()

    return 1 if (report["psi"] > ALERT).any() else 0


if __name__ == "__main__":
    sys.exit(main())
