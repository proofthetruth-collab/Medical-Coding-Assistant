import pandas as pd

patients = pd.read_csv("ehr_data/patients.csv")
diagnoses = pd.read_csv("ehr_data/diagnoses.csv")
medications = pd.read_csv("ehr_data/medications.csv")
labs = pd.read_csv("ehr_data/lab_results.csv")

med_features = (
    medications
    .groupby("patient_id")
    .agg(
        med_count=("medication", "count")
    )
    .reset_index()
)

statins = [
    "Rosuvastatin",
    "Atorvastatin",
    "Simvastatin"
]

bp_meds = [
    "Lisinopril",
    "Losartan",
    "Metoprolol"
]

diabetes_meds = [
    "Metformin",
    "Jardiance",
    "Insulin"
]

medications["takes_statin"] = (
    medications["medication"]
    .isin(statins)
    .astype(int)
)

medications["takes_bp_med"] = (
    medications["medication"]
    .isin(bp_meds)
    .astype(int)
)

medications["takes_diabetes_med"] = (
    medications["medication"]
    .isin(diabetes_meds)
    .astype(int)
)

med_flags = (
    medications
    .groupby("patient_id")
    .agg(
        takes_statin=("takes_statin", "max"),
        takes_bp_med=("takes_bp_med", "max"),
        takes_diabetes_med=("takes_diabetes_med", "max")
    )
    .reset_index()
)

important_labs = [
    "glucose_fasting",
    "HbA1c",
    "creatinine",
    "eGFR",
    "LDL",
    "HDL",
    "total_cholesterol",
    "triglycerides"
]

labs_filtered = labs[
    labs["test_name"].isin(
        important_labs
    )
]

labs_filtered = labs_filtered.sort_values(
    "test_date"
)

labs_latest = (
    labs_filtered
    .groupby(
        ["patient_id", "test_name"]
    )
    .tail(1)
)

lab_features = (
    labs_latest
    .pivot(
        index="patient_id",
        columns="test_name",
        values="value"
    )
    .reset_index()
)

dataset = (
    patients
    .merge(
        diagnoses[
            ["patient_id",
             "primary_icd10"]
        ],
        on="patient_id",
        how="inner"
    )
    .merge(
        med_features,
        on="patient_id",
        how="left"
    )
    .merge(
        med_flags,
        on="patient_id",
        how="left"
    )
    .merge(
        lab_features,
        on="patient_id",
        how="left"
    )
)

dataset.fillna(0, inplace=True)

dataset.to_csv(
    "ehr_data/processed/processed_dataset.csv",
    index=False
)

print("Processed dataset saved.")



