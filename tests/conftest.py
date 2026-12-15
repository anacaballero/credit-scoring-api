import pytest


@pytest.fixture(autouse=True)
def prediction_log(tmp_path, monkeypatch):
    """Send the API's prediction log to a temporary file during the tests."""
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(path))
    return path
