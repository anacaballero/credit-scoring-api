"""Credit scoring API: send one loan application, get the probability of default."""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.joblib"
artifact = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Credit scoring API",
    description="Probability that a loan applicant will default (German Credit data).",
    version="1.0.0",
)


class Application(BaseModel):
    """One loan application. Allowed values are the ones in the training data."""

    job: Literal[0, 1, 2, 3] = Field(description="0 unskilled non-resident, 1 unskilled resident, 2 skilled, 3 highly skilled")
    housing: Literal["own", "rent", "free"]
    saving_accounts: Literal["little", "moderate", "quite rich", "rich", "not_known"]
    checking_account: Literal["little", "moderate", "rich", "not_known"]
    credit_amount: int = Field(gt=0, le=100_000, description="Loan amount in Deutsche Mark")
    duration: int = Field(gt=0, le=120, description="Loan duration in months")
    purpose: Literal[
        "business",
        "car",
        "domestic appliances",
        "education",
        "furniture/equipment",
        "radio/TV",
        "repairs",
        "vacation/others",
    ]
    age: int = Field(ge=18, le=100)

    model_config = {
        "json_schema_extra": {
            "example": {
                "job": 2,
                "housing": "own",
                "saving_accounts": "little",
                "checking_account": "moderate",
                "credit_amount": 5951,
                "duration": 48,
                "purpose": "radio/TV",
                "age": 22,
            }
        }
    }


class Prediction(BaseModel):
    default_probability: float
    decision: Literal["approve", "review"]
    threshold: float
    model: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": artifact["model_name"]}


@app.post("/predict", response_model=Prediction)
def predict(application: Application) -> Prediction:
    row = pd.DataFrame([application.model_dump()])[artifact["features"]]
    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = artifact["threshold"]
    return Prediction(
        default_probability=round(probability, 4),
        decision="review" if probability >= threshold else "approve",
        threshold=round(threshold, 4),
        model=artifact["model_name"],
    )
