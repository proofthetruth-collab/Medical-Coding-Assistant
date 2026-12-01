import pandas as pd

dataset = pd.read_csv(
    "ehr_data/processed/processed_dataset.csv"
)

print(dataset.info())

print("\nMissing Values:")
print(dataset.isnull().sum())

print("\nTarget Distribution:")
print(dataset["primary_icd10"].value_counts())
