from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

model = joblib.load('churn_model.pkl')
scaler = joblib.load('churn_scaler.pkl')
features = joblib.load('churn_features.pkl')

class Customer(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: int
    PhoneService: int
    MultipleLines: int
    InternetService: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: int
    PaperlessBilling: int
    PaymentMethod: int
    MonthlyCharges: float
    TotalCharges: float

@app.post("/predict")
def predict(customer: Customer):
    data = dict(customer)
    df = pd.DataFrame([data])

    df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['TenureGroup'] = pd.cut(df['tenure'], bins=[0,12,24,48,60,72], labels=[1,2,3,4,5])
    df['TenureGroup'] = df['TenureGroup'].astype(int)
    df['MultipleServices'] = (df['PhoneService'] + df['OnlineSecurity'] +
                              df['OnlineBackup'] + df['DeviceProtection'] +
                              df['TechSupport'] + df['StreamingTV'] +
                              df['StreamingMovies'])
    df['IsNewCustomer'] = (df['tenure'] <= 12).astype(int)
    df['IsLongTermCustomer'] = (df['tenure'] >= 48).astype(int)
    df['HighSpender'] = (df['MonthlyCharges'] > 65).astype(int)
    df['ChargePerService'] = df['MonthlyCharges'] / (df['MultipleServices'] + 1)

    df = df[features]
    scaled = scaler.transform(df)
    prob = model.predict_proba(scaled)[0][1]
    prediction = "Churn" if prob > 0.5 else "No Churn"

    return {
        "prediction": prediction,
        "probability": round(float(prob) * 100, 2),
        "risk": "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
    }

@app.get("/")
def root():
    return {"status": "Churn Predictor API running! 🚀"}