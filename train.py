import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import random
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

rows = []
for i in range(1000):
    tenure = random.randint(1, 60)
    num_products = random.randint(1, 4)
    monthly_charges = round(random.uniform(20, 120), 2)
    total_charges = round(monthly_charges * tenure * random.uniform(0.8, 1.2), 2)
    support_calls = random.randint(0, 10)
    last_login_days = random.randint(1, 180)
    contract_type = random.choice(["month-to-month", "one-year", "two-year"])
    payment_method = random.choice(["credit card", "bank transfer", "electronic check"])

    churn_prob = 0.1
    if contract_type == "month-to-month":
        churn_prob += 0.3
    if support_calls > 5:
        churn_prob += 0.2
    if last_login_days > 90:
        churn_prob += 0.2
    if tenure < 12:
        churn_prob += 0.1
    churn_prob = min(churn_prob, 0.95)
    churn = 1 if random.random() < churn_prob else 0

    rows.append({
        "tenure": tenure,
        "num_products": num_products,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_calls": support_calls,
        "last_login_days": last_login_days,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "churn": churn
    })

df = pd.DataFrame(rows)

le_contract = LabelEncoder()
le_payment = LabelEncoder()
df["contract_type"] = le_contract.fit_transform(df["contract_type"])
df["payment_method"] = le_payment.fit_transform(df["payment_method"])

features = ["tenure", "num_products", "monthly_charges", "total_charges",
            "support_calls", "last_login_days", "contract_type", "payment_method"]

X = df[features]
y = df["churn"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "model.pkl")
joblib.dump(le_contract, "le_contract.pkl")
joblib.dump(le_payment, "le_payment.pkl")
joblib.dump(features, "features.pkl")

print("Model trained and saved.")