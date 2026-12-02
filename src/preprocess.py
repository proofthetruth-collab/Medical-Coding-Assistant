import pandas as pd
from sklearn.model_selection import train_test_split

dataset = pd.read_csv(
    "ehr_data/processed/processed_dataset.csv"
)

print(dataset.info())

print("\nMissing Values:")
print(dataset.isnull().sum())

print("\nTarget Distribution:")
print(dataset["primary_icd10"].value_counts())

X = dataset.drop(["patient_id", "primary_icd10"], axis=1)
y = dataset["primary_icd10"]

X = pd.get_dummies(
    X,
    columns=[
        "sex",
        "smoking_status",
        "alcohol_use",
        "exercise_level",
        "insurance_type"
    ],
    drop_first=True
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train.to_csv("ehr_data/processed/X_train.csv", index=False)
X_test.to_csv("ehr_data/processed/X_test.csv", index=False)

y_train.to_csv("ehr_data/processed/y_train.csv", index=False)
y_test.to_csv("ehr_data/processed/y_test.csv", index=False)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

