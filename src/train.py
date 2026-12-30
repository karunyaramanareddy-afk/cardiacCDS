
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

# 1. Load Data
df = pd.read_csv("data/heart.csv")
df = df.dropna()

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]
X = df[FEATURES]
y = df["target"]

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train XGBoost
model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 5. Build SHAP Explainer
explainer = shap.TreeExplainer(model)

# Sanity check SHAP on one patient
sample = X_test.iloc[[0]]
shap_values = explainer.shap_values(sample)
print("\nSample Patient Prediction Probability:", round(float(y_prob[0]), 4))
top_factors = sorted(
    zip(FEATURES, shap_values[0]), key=lambda x: abs(x[1]), reverse=True
)[:3]
print("Top 3 SHAP Risk Drivers:", [(f, round(float(v), 4)) for f, v in top_factors])

# 6. Save Artifacts
joblib.dump(model, "models/xgb_heart_model.pkl")
joblib.dump(explainer, "models/shap_explainer.pkl")
joblib.dump(FEATURES, "models/feature_names.pkl")
print("\nSaved model, explainer, and feature list to models/")

