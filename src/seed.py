import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000/predict"

df = pd.read_csv("data/heart.csv").dropna().head(20)

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

print(f"Seeding {len(df)} patients into CardiacCDS...")
for i, row in df.iterrows():
    payload = {f: float(row[f]) if f == "oldpeak" else int(row[f]) for f in FEATURES}
    res = requests.post(API_URL, json=payload)
    if res.status_code == 200:
        data = res.json()
        print(f"  Patient {data['patient_id']} -> {data['risk_tier']} ({data['risk_probability']})")
    else:
        print(f"  Row {i} failed: {res.status_code} {res.text}")

print("Done seeding!")
