import pandas as pd

patients = pd.read_csv("ehr_data/patients.csv")
diagnoses = pd.read_csv("ehr_data/diagnoses.csv")

dataset = patients.merge(
    diagnoses[["patient_id", "primary_icd10"]],
    on="patient_id",
    how="inner"
)

dataset.to_csv(
    "ehr_data/processed/processed_dataset.csv",
    index=False
)

print("Processed dataset saved.")