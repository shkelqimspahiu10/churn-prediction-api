from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_high_risk():
    response = client.post("/predict", json={
        "tenure": 2,
        "num_products": 1,
        "monthly_charges": 110.0,
        "total_charges": 220.0,
        "support_calls": 9,
        "last_login_days": 150,
        "contract_type": "month-to-month",
        "payment_method": "electronic check"
    })
    assert response.status_code == 200
    data = response.json()
    assert "churn_prediction" in data
    assert "churn_probability" in data
    assert "risk_level" in data
    assert data["churn_probability"] >= 0
    assert data["churn_probability"] <= 1

def test_predict_low_risk():
    response = client.post("/predict", json={
        "tenure": 48,
        "num_products": 3,
        "monthly_charges": 45.0,
        "total_charges": 2160.0,
        "support_calls": 1,
        "last_login_days": 5,
        "contract_type": "two-year",
        "payment_method": "bank transfer"
    })
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] == 0

def test_invalid_contract_type():
    response = client.post("/predict", json={
        "tenure": 12,
        "num_products": 2,
        "monthly_charges": 60.0,
        "total_charges": 720.0,
        "support_calls": 3,
        "last_login_days": 30,
        "contract_type": "invalid-contract",
        "payment_method": "credit card"
    })
    assert response.status_code == 422    