import pandas as pd

from monitor import REFERENCE, drift_report

REFERENCE_DATA = pd.read_csv(REFERENCE)


def test_same_data_is_stable():
    live = REFERENCE_DATA.sample(500, random_state=0)
    report = drift_report(REFERENCE_DATA, live)
    assert (report["status"] == "stable").all()


def test_larger_loans_are_detected():
    live = REFERENCE_DATA.sample(500, random_state=0).assign(
        credit_amount=lambda df: df["credit_amount"] * 3
    )
    report = drift_report(REFERENCE_DATA, live).set_index("variable")
    assert report.loc["credit_amount", "status"] == "shifted"
    assert report.loc["age", "status"] == "stable"
