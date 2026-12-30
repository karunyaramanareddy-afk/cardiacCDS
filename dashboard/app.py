import os
import json
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="CardiacCDS — Clinical Decision Support",
    page_icon="🫀",
    layout="wide",
)

st.title("🫀 CardiacCDS — Cardiac Risk Triage & Explainability Dashboard")
st.caption("Clinical Decision Support Prototype powered by XGBoost, SHAP, FastAPI & PostgreSQL")

# Check API health
try:
    health = requests.get(f"{API_URL}/health", timeout=5)
    api_online = health.status_code == 200
except Exception:
    api_online = False

if not api_online:
    st.error(f"Cannot reach backend API at `{API_URL}`. Make sure FastAPI (`uvicorn api.main:app --reload`) is running.")
    st.stop()

tab1, tab2 = st.tabs(["📋 Live Triage Queue & Clinician Review", "➕ New Patient Risk Assessment"])

# ---------------------------------------------------------
# TAB 1: LIVE TRIAGE QUEUE
# ---------------------------------------------------------
with tab1:
    st.subheader("Prioritized Patient Triage Queue")
    col_refresh, col_filter = st.columns([1, 3])
    with col_refresh:
        if st.button("🔄 Refresh Queue"):
            st.rerun()
    with col_filter:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["HIGH", "MODERATE", "LOW"],
            default=["HIGH", "MODERATE", "LOW"],
        )

    res = requests.get(f"{API_URL}/queue?limit=100")
    if res.status_code == 200:
        queue_data = res.json()["queue"]
        if not queue_data:
            st.info("No predictions in the database yet. Seed patients or use the New Patient tab.")
        else:
            df = pd.DataFrame(queue_data)
            df = df[df["risk_tier"].isin(tier_filter)]

            # Top KPI metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Shown", len(df))
            m2.metric("HIGH Risk", int((df["risk_tier"] == "HIGH").sum()))
            m3.metric("MODERATE Risk", int((df["risk_tier"] == "MODERATE").sum()))
            m4.metric("LOW Risk", int((df["risk_tier"] == "LOW").sum()))

            # Display table
            display_cols = [
                "prediction_id", "patient_id", "age", "sex",
                "trestbps", "chol", "risk_probability", "risk_tier", "predicted_at"
            ]
            st.dataframe(
                df[display_cols].sort_values("risk_probability", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

            st.divider()
            st.subheader("🔍 Inspect Patient Explanation (SHAP) & Submit Clinician Review")

            selected_pid = st.selectbox(
                "Select prediction_id to inspect",
                options=df["prediction_id"].tolist(),
            )
            row = df[df["prediction_id"] == selected_pid].iloc[0]

            c_left, c_right = st.columns([1.2, 1])

            with c_left:
                st.markdown(f"**Patient #{row['patient_id']}** | Age: **{row['age']}** | BP: **{row['trestbps']}** | Chol: **{row['chol']}**")
                st.markdown(f"Risk Probability: **{row['risk_probability']:.2%}** — Tier: **`{row['risk_tier']}`**")

                factors = row["top_risk_factors"]
                if isinstance(factors, str):
                    factors = json.loads(factors)
                fdf = pd.DataFrame(factors)
                if not fdf.empty:
                    fdf["direction"] = fdf["shap_value"].apply(lambda v: "Increases Risk" if v > 0 else "Lowers Risk")
                    fig = px.bar(
                        fdf.sort_values("shap_value"),
                        x="shap_value",
                        y="feature",
                        color="direction",
                        orientation="h",
                        title="Top SHAP Risk Drivers",
                        color_discrete_map={"Increases Risk": "#e63946", "Lowers Risk": "#2a9d8f"},
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with c_right:
                st.markdown("### Clinician Review")
                decision = st.radio(
                    "Decision",
                    options=["APPROVED", "FOLLOW_UP", "OVERRIDDEN"],
                    horizontal=True,
                )
                notes = st.text_area("Clinical Notes", placeholder="Enter assessment or follow-up plan...")
                if st.button("Save Review", type="primary"):
                    payload = {
                        "prediction_id": int(selected_pid),
                        "clinician_decision": decision,
                        "notes": notes,
                    }
                    rev_res = requests.post(f"{API_URL}/review", json=payload)
                    if rev_res.status_code == 200:
                        st.success(f"Review saved (ID #{rev_res.json()['review_id']})")
                    else:
                        st.error(f"Failed to save review: {rev_res.text}")
    else:
        st.error(f"Failed to fetch queue: {res.text}")



# ---------------------------------------------------------
# TAB 2: NEW PATIENT RISK CALCULATOR
# ---------------------------------------------------------
with tab2:
    st.subheader("Predict Cardiac Risk for a New Patient")
    st.caption("Hover over any (?) icon next to a field for a quick explanation, or open the guide below for full details.")

    with st.expander("📖 Click here for a complete plain-English guide to every field"):
        st.markdown("""
- **Age (years):** Patient's age. Cardiac risk generally increases with age.
- **Sex:** Biological sex (`Male` or `Female`).
- **Chest Pain Type (`cp`):**
  - `0 — Typical Angina`: Chest pain/pressure caused by reduced blood flow to the heart (often during exertion).
  - `1 — Atypical Angina`: Chest discomfort that doesn't have all classic heart-pain traits.
  - `2 — Non-Anginal Pain`: Chest pain likely unrelated to the heart (e.g., muscle or acid reflux).
  - `3 — Asymptomatic`: No chest pain reported.
- **Resting Blood Pressure (`trestbps`):** Blood pressure in **mm Hg** measured while resting (normal is around `120`; high is `130–140+`).
- **Serum Cholesterol (`chol`):** Total blood cholesterol in **mg/dl** (healthy is typically `< 200`; high is `240+`).
- **Fasting Blood Sugar (`fbs`):** Blood sugar measured after 8+ hours without eating (**mg/dl**). The model uses `> 120 mg/dl` as the cutoff—type the exact number here and the app converts it automatically!
- **Resting ECG Results (`restecg`):** Electrical activity of the heart at rest:
  - `0 — Normal`: No unusual patterns.
  - `1 — ST-T Wave Abnormality`: Minor/moderate changes in the heart's recovery wave.
  - `2 — Left Ventricular Hypertrophy`: Signs the heart's main pumping chamber is thickened.
- **Max Heart Rate Achieved (`thalach`):** Highest heart rate (**beats per minute / bpm**) reached during a stress/exercise test.
- **Exercise-Induced Angina (`exang`):** Whether exercise triggered chest pain (`0 = No`, `1 = Yes`).
- **ST Depression (`oldpeak`):** On an ECG (electrocardiogram), the **ST segment** is the flat line between heartbeats. If it **dips below normal during exercise** compared to rest, that's **ST depression** (measured in **mm**, usually `0.0` to `4.0+`). Higher values can signal the heart isn't getting enough oxygen during exertion.
- **Peak Exercise ST Slope (`slope`):** The shape/direction of that ST segment during peak exercise:
  - `0 — Upsloping`: Goes upward (generally lowest concern).
  - `1 — Flat`: Stays horizontal (moderate concern).
  - `2 — Downsloping`: Slants downward (highest concern).
- **Major Vessels Colored (`ca`):** Number of major coronary arteries (`0–4`) clearly visible during a dye X-ray (**fluoroscopy**).
- **Thalassemia / Thal Test (`thal`):** Result of a blood-flow stress test (thallium scan) checking how well blood reaches the heart muscle:
  - `0 — Unknown / Normal`
  - `1 — Fixed Defect`: Reduced blood flow both at rest and during exercise (possible old scarring).
  - `2 — Normal`: Normal blood flow.
  - `3 — Reversible Defect`: Blood flow drops during exercise but returns at rest (sign of narrowed arteries).
        """)

    # Human-readable labels mapped to the dataset's numeric codes
    cp_map = {
        0: "0 — Typical Angina (Chest pain from heart stress)",
        1: "1 — Atypical Angina",
        2: "2 — Non-Anginal Pain",
        3: "3 — Asymptomatic (No chest pain)",
    }
    restecg_map = {
        0: "0 — Normal",
        1: "1 — ST-T Wave Abnormality",
        2: "2 — Left Ventricular Hypertrophy",
    }
    exang_map = {
        0: "0 — No",
        1: "1 — Yes",
    }
    slope_map = {
        0: "0 — Upsloping",
        1: "1 — Flat",
        2: "2 — Downsloping",
    }
    thal_map = {
        0: "0 — Unknown / Normal",
        1: "1 — Fixed Defect",
        2: "2 — Normal",
        3: "3 — Reversible Defect",
    }

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(
                "Age (years)", min_value=18, max_value=100, value=54, step=1,
                help="Patient's age in years. Cardiac risk generally rises with age."
            )
            sex = st.selectbox(
                "Sex", options=[1, 0],
                format_func=lambda x: "Male" if x == 1 else "Female",
                help="Biological sex (used as 1=Male, 0=Female by the model)."
            )
            cp = st.selectbox(
                "Chest Pain Type", options=list(cp_map.keys()),
                format_func=lambda x: cp_map[x],
                help="0=Typical heart pain, 1=Atypical, 2=Non-heart pain, 3=No chest pain."
            )
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=130, step=1,
                help="Resting systolic blood pressure in mm Hg (normal ~120, high 130–140+)."
            )
            chol = st.number_input(
                "Serum Cholesterol (mg/dl)", min_value=80, max_value=600, value=240, step=1,
                help="Total cholesterol in mg/dl (desirable <200, high 240+)."
            )
        with c2:
            fbs_value = st.number_input(
                "Fasting Blood Sugar (mg/dl)", min_value=40, max_value=500, value=100, step=1,
                help="Enter the exact fasting blood sugar in mg/dl. The model automatically checks if it is > 120 mg/dl."
            )
            restecg = st.selectbox(
                "Resting ECG Results", options=list(restecg_map.keys()),
                format_func=lambda x: restecg_map[x],
                help="0=Normal, 1=ST-T wave abnormality, 2=Left ventricular hypertrophy."
            )
            thalach = st.number_input(
                "Max Heart Rate Achieved (bpm)", min_value=50, max_value=250, value=150, step=1,
                help="Highest heart rate (beats per minute) reached during a stress test."
            )
            exang = st.selectbox(
                "Exercise-Induced Angina", options=list(exang_map.keys()),
                format_func=lambda x: exang_map[x],
                help="Did exercise trigger chest pain? (0=No, 1=Yes)."
            )
        with c3:
            oldpeak = st.number_input(
                "ST Depression — oldpeak (mm)", min_value=0.0, max_value=10.0, value=1.0, step=0.1,
                help="How far the ECG's ST line dips below normal during exercise vs. rest (in mm). Higher = greater oxygen stress on the heart."
            )
            slope = st.selectbox(
                "Peak Exercise ST Slope", options=list(slope_map.keys()),
                format_func=lambda x: slope_map[x],
                help="Shape of the ST segment during peak exercise: 0=Upsloping, 1=Flat, 2=Downsloping."
            )
            ca = st.number_input(
                "Major Vessels Colored (0–4)", min_value=0, max_value=4, value=0, step=1,
                help="Number of major coronary arteries (0–4) visible on a fluoroscopy dye X-ray."
            )
            thal = st.selectbox(
                "Thalassemia (Thal Test)", options=list(thal_map.keys()),
                format_func=lambda x: thal_map[x],
                help="Heart blood-flow scan result: 0=Unknown, 1=Fixed defect, 2=Normal, 3=Reversible defect."
            )

        submitted = st.form_submit_button("Predict & Add to Triage Queue", type="primary")

    if submitted:
        # Automatically convert exact mg/dl reading into the 0/1 flag the trained model expects
        fbs_flag = 1 if fbs_value > 120 else 0

        payload = {
            "age": int(age), "sex": int(sex), "cp": int(cp),
            "trestbps": int(trestbps), "chol": int(chol), "fbs": int(fbs_flag),
            "restecg": int(restecg), "thalach": int(thalach), "exang": int(exang),
            "oldpeak": float(oldpeak), "slope": int(slope), "ca": int(ca), "thal": int(thal),
        }
        p_res = requests.post(f"{API_URL}/predict", json=payload)
        if p_res.status_code == 200:
            data = p_res.json()
            st.success(
                f"Saved! Patient #{data['patient_id']} → **{data['risk_tier']}** "
                f"({data['risk_probability']:.2%}) | Fasting Blood Sugar: {fbs_value} mg/dl (Flag: {fbs_flag})"
            )
            st.json(data["top_risk_factors"])
        else:
            st.error(f"Prediction failed: {p_res.text}")
            