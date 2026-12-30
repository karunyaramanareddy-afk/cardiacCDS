import json
import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.db import get_db

app = FastAPI(title="CardiacCDS API", version="1.0.0")

# Load Day 1 artifacts once at startup
model = joblib.load("models/xgb_heart_model.pkl")
explainer = joblib.load("models/shap_explainer.pkl")
FEATURES = joblib.load("models/feature_names.pkl")


class PatientInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


class ReviewInput(BaseModel):
    prediction_id: int
    clinician_decision: str  # APPROVED, OVERRIDDEN, FOLLOW_UP
    notes: str = ""


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "HIGH"
    elif prob >= 0.35:
        return "MODERATE"
    return "LOW"


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict_risk(patient: PatientInput, db: Session = Depends(get_db)):
    data_dict = patient.model_dump()
    df = pd.DataFrame([data_dict])[FEATURES]

    # Predict probability
    prob = float(model.predict_proba(df)[0, 1])
    tier = assign_risk_tier(prob)

    # SHAP explanation
    shap_values = explainer.shap_values(df)[0]
    top_factors = sorted(
        zip(FEATURES, shap_values), key=lambda x: abs(x[1]), reverse=True
    )[:5]
    top_factors_list = [
        {"feature": f, "shap_value": round(float(v), 4)} for f, v in top_factors
    ]

    # Insert patient into DB
    insert_patient = text("""
        INSERT INTO patients (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)
        VALUES (:age, :sex, :cp, :trestbps, :chol, :fbs, :restecg, :thalach, :exang, :oldpeak, :slope, :ca, :thal)
        RETURNING patient_id
    """)
    patient_id = db.execute(insert_patient, data_dict).scalar()

    # Insert prediction into DB
    insert_pred = text("""
        INSERT INTO risk_predictions (patient_id, risk_probability, risk_tier, top_risk_factors)
        VALUES (:patient_id, :risk_probability, :risk_tier, :top_risk_factors)
        RETURNING prediction_id
    """)
    prediction_id = db.execute(
        insert_pred,
        {
            "patient_id": patient_id,
            "risk_probability": round(prob, 4),
            "risk_tier": tier,
            "top_risk_factors": json.dumps(top_factors_list),
        },
    ).scalar()

    db.commit()

    return {
        "patient_id": patient_id,
        "prediction_id": prediction_id,
        "risk_probability": round(prob, 4),
        "risk_tier": tier,
        "top_risk_factors": top_factors_list,
    }


@app.get("/queue")
def get_triage_queue(limit: int = 50, db: Session = Depends(get_db)):
    query = text("""
        SELECT
            rp.prediction_id,
            rp.patient_id,
            p.age,
            p.sex,
            p.cp,
            p.trestbps,
            p.chol,
            rp.risk_probability,
            rp.risk_tier,
            rp.top_risk_factors,
            rp.predicted_at
        FROM risk_predictions rp
        JOIN patients p ON rp.patient_id = p.patient_id
        ORDER BY rp.risk_probability DESC
        LIMIT :limit
    """)
    rows = db.execute(query, {"limit": limit}).mappings().all()
    return {"count": len(rows), "queue": [dict(r) for r in rows]}


@app.post("/review")
def submit_review(review: ReviewInput, db: Session = Depends(get_db)):
    # Verify prediction exists
    exists = db.execute(
        text("SELECT 1 FROM risk_predictions WHERE prediction_id = :pid"),
        {"pid": review.prediction_id},
    ).scalar()
    if not exists:
        raise HTTPException(status_code=404, detail="prediction_id not found")

    insert_review = text("""
        INSERT INTO clinician_reviews (prediction_id, clinician_decision, notes)
        VALUES (:prediction_id, :clinician_decision, :notes)
        RETURNING review_id
    """)
    review_id = db.execute(insert_review, review.model_dump()).scalar()
    db.commit()
    return {"review_id": review_id, "status": "saved"}
