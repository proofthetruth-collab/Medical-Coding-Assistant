import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report)
from sklearn.ensemble import RandomForestClassifier

X_train = pd.read_csv("ehr_data/processed/X_train.csv")
X_test = pd.read_csv("ehr_data/processed/X_test.csv")

y_train = pd.read_csv("ehr_data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("ehr_data/processed/y_test.csv").squeeze()

print(X_train.dtypes)

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))


rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_preds = rf.predict(X_test)

print(
    "Random Forest Accuracy:",
    accuracy_score(y_test, rf_preds)
)


print(
    "Logistic F1:",
    f1_score(
        y_test,
        preds,
        average="weighted"
    )
)

print(
    "Random Forest F1:",
    f1_score(
        y_test,
        rf_preds,
        average="weighted"
    )
)

print(
    classification_report(
        y_test,
        rf_preds
    )
)