# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import tensorflow as tf
import pandas as pd
import numpy as np
from typing import Literal

app = FastAPI(
    title="Bank Customer Churn Prediction API",
    description="Predicts probability of customer churn (exit)",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
PNB_DIR = BASE_DIR.parent / "pynb"

preprocessor = joblib.load(str(PNB_DIR / "preprocessor.pkl"))
model = tf.keras.models.load_model(str(PNB_DIR / "churn_model.h5"))



# ─── Input schema (Pydantic model) ─────────────────────────────────
class CustomerData(BaseModel):
    CreditScore:      int = Field(..., ge=300, le=850)
    Geography:        Literal["France", "Germany", "Spain"]
    Gender:           Literal["Male", "Female"]
    Age:              int = Field(..., ge=18, le=92)
    Tenure:           int = Field(..., ge=0, le=10)
    Balance:          float = Field(..., ge=0)
    NumOfProducts:    int = Field(..., ge=1, le=4)
    HasCrCard:        Literal[0, 1]
    IsActiveMember:   Literal[0, 1]
    EstimatedSalary:  float = Field(..., ge=0)


# ─── Response schema ───────────────────────────────────────────────
class PredictionResponse(BaseModel):
    churn_probability: float
    risk_level: str
    threshold_used: float = 0.5


@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer: CustomerData):
    """
    Predict churn probability for a single customer
    """
    try:
        # Convert to DataFrame (must match training column order)
        df = pd.DataFrame([customer.model_dump()])

        # Preprocess
        X = preprocessor.transform(df)

        # Predict
        prob = float(model.predict(X, verbose=0)[0][0])

        return PredictionResponse(
            churn_probability=prob,
            risk_level="High Risk – Likely to Churn" if prob > 0.5 else "Low Risk – Likely to Stay"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)