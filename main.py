from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Churn Prediction API", version="1.0")

model = joblib.load("model.pkl")
le_contract = joblib.load("le_contract.pkl")
le_payment = joblib.load("le_payment.pkl")
features = joblib.load("features.pkl")

VALID_CONTRACTS = ["month-to-month", "one-year", "two-year"]
VALID_PAYMENTS = ["credit card", "bank transfer", "electronic check"]

class CustomerData(BaseModel):
    tenure: int
    num_products: int
    monthly_charges: float
    total_charges: float
    support_calls: int
    last_login_days: int
    contract_type: str
    payment_method: str

class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_level: str

@app.get("/")
def root():
    return {"message": "Churn Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    if customer.contract_type not in VALID_CONTRACTS:
        raise HTTPException(status_code=422, detail=f"Invalid contract_type. Must be one of {VALID_CONTRACTS}")
    if customer.payment_method not in VALID_PAYMENTS:
        raise HTTPException(status_code=422, detail=f"Invalid payment_method. Must be one of {VALID_PAYMENTS}")

    contract_encoded = le_contract.transform([customer.contract_type])[0]
    payment_encoded = le_payment.transform([customer.payment_method])[0]

    input_df = pd.DataFrame([{
        "tenure": customer.tenure,
        "num_products": customer.num_products,
        "monthly_charges": customer.monthly_charges,
        "total_charges": customer.total_charges,
        "support_calls": customer.support_calls,
        "last_login_days": customer.last_login_days,
        "contract_type": contract_encoded,
        "payment_method": payment_encoded
    }])

    prediction = model.predict(input_df)[0]
    probability = round(model.predict_proba(input_df)[0][1], 4)

    if probability >= 0.7:
        risk_level = "HIGH"
    elif probability >= 0.4:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return PredictionResponse(
        churn_prediction=int(prediction),
        churn_probability=probability,
        risk_level=risk_level
    )

@app.post("/predict/batch")
def predict_batch(customers: list[CustomerData]):
    return [predict(customer) for customer in customers]