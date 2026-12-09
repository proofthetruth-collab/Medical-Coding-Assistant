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

for c in conditions:
    print(f"• {c}")

print("\nTop ICD-10 Recommendations:\n")

if "obesity" in conditions:
    print("1. E66.9 - Obesity")

if "hypertension" in conditions:
    print("2. I10 - Essential Hypertension")

if "hyperlipidemia" in conditions:
    print("3. E78.5 - Hyperlipidemia")

if "diabetes" in conditions:
    print("4. E11.9 - Type 2 Diabetes Mellitus")

if "anxiety" in conditions:
    print("5. F41.9 - Anxiety Disorder")