import pandas as pd
import numpy as np
import joblib

model = joblib.load(
    "models/best_model.pkl"
)

label_encoder = joblib.load(
    "models/label_encoder.pkl"
)

print(
    "\n===== ICD-10 CODING ASSISTANT =====\n"
)

patient_description = input(
    "Describe the patient:\n\n"
)

print(
    "\nPatient Summary:\n"
)

print(patient_description)

if not patient_description.strip():
    print(
        "\nPlease provide patient information."
    )
    exit()

conditions = []

text = patient_description.lower()

if "obesity" in text:
    conditions.append("obesity")

if "hypertension" in text:
    conditions.append("hypertension")

if "high blood pressure" in text:
    conditions.append("hypertension")

if "diabetes" in text:
    conditions.append("diabetes")

if "cholesterol" in text:
    conditions.append("hyperlipidemia")

if "anxiety" in text:
    conditions.append("anxiety")


print("\nDetected Conditions:\n")

if len(conditions) == 0:

    print(
        "\nI couldn't identify any supported clinical conditions."
    )

    print(
        "Try mentioning conditions such as hypertension, diabetes, obesity, hyperlipidemia, or anxiety."
    )

    exit()

for c in conditions:
    print(f"• {c}")

patient = pd.read_csv(
    "ehr_data/processed/X_test.csv"
).head(1).copy()

if "obesity" in conditions:
    patient["bmi"] = 35

if "hypertension" in conditions:
    patient["systolic_bp"] = 150
    patient["diastolic_bp"] = 95

if "hyperlipidemia" in conditions:
    patient["LDL"] = 160
    patient["total_cholesterol"] = 240

if "diabetes" in conditions:
    patient["HbA1c"] = 8.0
    patient["glucose_fasting"] = 170

if "anxiety" in conditions:
    patient["heart_rate"] = 95

probabilities = model.predict_proba(
    patient
)[0]

top3_idx = np.argsort(
    probabilities
)[-3:][::-1]

top3_codes = label_encoder.inverse_transform(
    top3_idx
)

top3_probs = probabilities[
    top3_idx
]

icd_descriptions = {
    "I10": "Essential Hypertension",
    "E11.9": "Type 2 Diabetes Mellitus",
    "E78.5": "Hyperlipidemia",
    "E66.9": "Obesity",
    "N18.3": "Chronic Kidney Disease Stage 3",
    "F41.9": "Anxiety Disorder",
    "M19.90": "Osteoarthritis",
    "J44.1": "COPD with Exacerbation",
    "I48.91": "Atrial Fibrillation",
    "E03.9": "Hypothyroidism"
}

print("\nModel Recommendations:\n")

valid_predictions = [
    (code, prob)
    for code, prob in zip(
        top3_codes,
        top3_probs
    )
    if prob >= 0.05
]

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

print("\nClinical Explanation:\n")

if "obesity" in conditions:
    print("- Elevated BMI indicators detected.")

if "hypertension" in conditions:
    print("- Blood pressure indicators suggest hypertension.")

if "hyperlipidemia" in conditions:
    print("- Cholesterol-related indicators detected.")

if "diabetes" in conditions:
    print("- Glucose and diabetes indicators detected.")

if "anxiety" in conditions:
    print("- Behavioral health indicators detected.")