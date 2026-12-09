import pandas as pd
import numpy as np
import joblib


# Load trained model
model = joblib.load(
    "models/best_model.pkl"
)

# Load label encoder
label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

# Use first patient from test set
patient = pd.read_csv(
    "ehr_data/processed/X_test.csv"
).head(1)

# Predict probabilities
probabilities = model.predict_proba(patient)[0]

# Get Top 3
top3_idx = np.argsort(
    probabilities
)[-3:][::-1]

top3_codes = (
    label_encoder.inverse_transform(
        top3_idx
    )
)

top3_probs = probabilities[top3_idx]

# Diagnosis descriptions
icd_descriptions = {

    "I10":
    "Essential Hypertension",

    "E11.9":
    "Type 2 Diabetes Mellitus",

    "E78.5":
    "Hyperlipidemia",

    "E66.9":
    "Obesity",

    "N18.3":
    "Chronic Kidney Disease Stage 3",

    "F41.9":
    "Anxiety Disorder",

    "M19.90":
    "Osteoarthritis",

    "J44.1":
    "COPD with Exacerbation",

    "I48.91":
    "Atrial Fibrillation",

    "E03.9":
    "Hypothyroidism"
}

print(
    "\n===== ICD-10 RECOMMENDATION ASSISTANT =====\n"
)

valid_predictions = [
    (code, prob)
    for code, prob in zip(top3_codes, top3_probs)
    if prob >= 0.05
]

print(
    "Top ICD-10 Recommendations:\n"
)

for i, (code, prob) in enumerate(
    valid_predictions,
    start=1
):


    description = (
        icd_descriptions.get(
            code,
            "Unknown Diagnosis"
        )
    )

    print(
        f"{i}. {code} - "
        f"{description} "
        f"({prob:.2%})"
    )


print(
    "\nClinical Factors Identified:\n"
)

if patient["bmi"].iloc[0] > 30:
    print("• Elevated BMI")

if patient["systolic_bp"].iloc[0] > 140:
    print("• Elevated Systolic BP")

if patient["diastolic_bp"].iloc[0] > 90:
    print("• Elevated Diastolic BP")

if (
    "LDL" in patient.columns and
    patient["LDL"].iloc[0] > 130
):
    print("• Elevated LDL Cholesterol")

if (
    "HbA1c" in patient.columns and
    patient["HbA1c"].iloc[0] > 6.5
):
    print("• Elevated HbA1c")

if (
    "glucose_fasting" in patient.columns and
    patient["glucose_fasting"].iloc[0] > 126
):
    print(
        "• Elevated Fasting Glucose"
    )

print(
    "\nTop-3 Recommendation Model "
    "Accuracy: 79.22%"
)