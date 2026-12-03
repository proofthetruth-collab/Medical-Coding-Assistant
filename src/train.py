import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report)
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("ICD10_Prediction")

X_train = pd.read_csv("ehr_data/processed/X_train.csv")
X_test = pd.read_csv("ehr_data/processed/X_test.csv")

y_train = pd.read_csv("ehr_data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("ehr_data/processed/y_test.csv").squeeze()

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))

print("Training Logistic Regression...")
model.fit(X_train, y_train)

print("Generating Logistic Predictions...")
preds = model.predict(X_test)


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

print("Training Random Forest...")
rf.fit(X_train, y_train)

print("Generating Random Forest Predictions...")
rf_preds = rf.predict(X_test)

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

print("Logging to MLflow...")

with mlflow.start_run(run_name="LogisticRegression"):

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("max_iter", 1000)

    mlflow.log_metric("accuracy", accuracy)

    # mlflow.sklearn.log_model(model, "model")
    print("MLflow metrics logged.")

with mlflow.start_run(run_name="RandomForest"):

    rf.fit(X_train, y_train)

    rf_preds = rf.predict(X_test)

    rf_accuracy = accuracy_score(y_test, rf_preds)

    rf_f1 = f1_score(
        y_test,
        rf_preds,
        average="weighted"
    )

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)

    mlflow.log_metric("accuracy", rf_accuracy)
    mlflow.log_metric("f1_score", rf_f1)

    print("Random Forest metrics logged.")

print("Training XGBoost...")

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

with mlflow.start_run(run_name="XGBoost"):

    xgb.fit(X_train, y_train_encoded)

    xgb_preds = xgb.predict(X_test)

    xgb_accuracy = accuracy_score(
        y_test_encoded,
        xgb_preds
    )

    xgb_f1 = f1_score(
        y_test_encoded,
        xgb_preds,
        average="weighted"
    )

    mlflow.log_param("model", "XGBoost")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("learning_rate", 0.1)

    mlflow.log_metric("accuracy", xgb_accuracy)
    mlflow.log_metric("f1_score", xgb_f1)

    print(
        "XGBoost Accuracy:",
        xgb_accuracy
    )

    print(
        "XGBoost F1:",
        xgb_f1
    )

    print("XGBoost metrics logged.")

print("Training XGBoost Depth 10...")

xgb2 = XGBClassifier(
    n_estimators=200,
    max_depth=10,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

with mlflow.start_run(run_name="XGBoost_Depth10"):

    xgb2.fit(X_train, y_train_encoded)

    xgb2_preds = xgb2.predict(X_test)

    xgb2_accuracy = accuracy_score(
        y_test_encoded,
        xgb2_preds
    )

    xgb2_f1 = f1_score(
        y_test_encoded,
        xgb2_preds,
        average="weighted"
    )

    mlflow.log_param("model", "XGBoost")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("learning_rate", 0.1)

    mlflow.log_metric("accuracy", xgb2_accuracy)
    mlflow.log_metric("f1_score", xgb2_f1)

    print(
        "XGBoost Depth10 Accuracy:",
        xgb2_accuracy
    )

    print(
        "XGBoost Depth10 F1:",
        xgb2_f1
    )
