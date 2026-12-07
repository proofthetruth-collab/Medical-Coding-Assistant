import joblib
import pandas as pd
import numpy as np

# Load trained model
model = joblib.load(
    "models/best_model.pkl"
)

# Load label encoder
label_encoder = joblib.load(
    "models/label_encoder.pkl"
)


# Example patient record
patient = pd.read_csv(
    "ehr_data/processed/X_test.csv"
).head(1)


# Prediction
prediction_encoded = model.predict(patient)

predicted_icd10 = label_encoder.inverse_transform(
    prediction_encoded
)


# Top 3 Predictions

import numpy as np

probabilities = model.predict_proba(patient)[0]

top3_idx = np.argsort(probabilities)[-3:][::-1]

top3_codes = label_encoder.inverse_transform(
    top3_idx
)

top3_probs = probabilities[top3_idx]

icd_descriptions = {
    "I10": "Essential Hypertension",
    "E11.9": "Type 2 Diabetes Mellitus",
    "E78.5": "Hyperlipidemia",
    "E66.9": "Obesity",
    "N18.3": "Chronic Kidney Disease Stage 3",
    "F41.9": "Anxiety Disorder",
    "M19.90": "Osteoarthritis",
    "J44.1": "COPD with Exacerbation",
    "E03.9": "Hypothyroidism",
    "I48.91": "Atrial Fibrillation"
}

print("\n===== TOP 3 ICD-10 RECOMMENDATIONS =====\n")

for i, (code, prob) in enumerate(
    zip(top3_codes, top3_probs),
    start=1
):
    print(
        f"{i}. {code} - "
        f"{icd_descriptions.get(code, 'Unknown Diagnosis')}"
        f" ({prob:.2%})"
    )

print("\n===== CLINICAL RATIONALE =====\n")

if patient["dx_hypertension"].iloc[0] == 1:
    print("- Hypertension documented.")

if patient["dx_type2_diabetes"].iloc[0] == 1:
    print("- Type 2 Diabetes documented.")

if patient["dx_hyperlipidemia"].iloc[0] == 1:
    print("- Hyperlipidemia documented.")

if patient["dx_chronic_kidney_disease"].iloc[0] == 1:
    print("- Chronic Kidney Disease documented.")

if patient["dx_obesity"].iloc[0] == 1:
    print("- Obesity documented.")