import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report, top_k_accuracy_score)
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import yaml

with open(
    "configs/config.yaml",
    "r"
) as file:

    config = yaml.safe_load(file)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("ICD10_Prediction")

X_train = pd.read_csv("ehr_data/processed/X_train.csv")
X_test = pd.read_csv("ehr_data/processed/X_test.csv")

y_train = pd.read_csv("ehr_data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("ehr_data/processed/y_test.csv").squeeze()

model = LogisticRegression(
    max_iter=config["logistic_regression"]["max_iter"],
    random_state=config["random_state"]
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))

print("Training Logistic Regression...")
model.fit(X_train, y_train)

print("Generating Logistic Predictions...")
preds = model.predict(X_test)


rf = RandomForestClassifier(
    n_estimators=config["random_forest"]["n_estimators"],
    max_depth=config["random_forest"]["max_depth"],
    min_samples_split=config["random_forest"]["min_samples_split"],
    class_weight="balanced",
    random_state=config["random_state"],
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

    xgb_probs = xgb.predict_proba(X_test)

    xgb_top3_accuracy = top_k_accuracy_score(y_test_encoded, xgb_probs, k=3)

    mlflow.log_metric("accuracy", xgb_accuracy)
    mlflow.log_metric("f1_score", xgb_f1)

    mlflow.log_metric("top3_accuracy", xgb_top3_accuracy)

    print(
        "XGBoost Accuracy:",
        xgb_accuracy
    )

    print(
        "XGBoost F1:",
        xgb_f1
    )

    print(
        "XGBoost Top-3 Accuracy:",
        xgb_top3_accuracy
    )

    print(
        "XGBoost Depth10 Top-3 Accuracy:",
        xgb_top3_accuracy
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

    xgb2_probs = xgb2.predict_proba(X_test)

    xgb2_top3_accuracy = top_k_accuracy_score(y_test_encoded, xgb2_probs, k=3)

    mlflow.log_metric("accuracy", xgb2_accuracy)
    mlflow.log_metric("f1_score", xgb2_f1)

    mlflow.log_metric("top3_accuracy", xgb2_top3_accuracy)

    print(
        "XGBoost Depth10 Accuracy:",
        xgb2_accuracy
    )

    print(
        "XGBoost Depth10 F1:",
        xgb2_f1
    )

    print(
        "XGBoost Top-3 Accuracy:",
        xgb2_top3_accuracy
    )

    print(
        "XGBoost Depth10 Top-3 Accuracy:",
        xgb2_top3_accuracy
    )

joblib.dump(
    xgb2,
    "models/best_model.pkl"
)

print("Best model saved.")

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

print("Label encoder saved.")

print("Training XGBoost Balanced...")

xgb3 = XGBClassifier(
    n_estimators=config["xgboost"]["n_estimators"],
    max_depth=config["xgboost"]["max_depth"],
    learning_rate=config["xgboost"]["learning_rate"],
    subsample=config["xgboost"]["subsample"],
    colsample_bytree=config["xgboost"]["colsample_bytree"],
    random_state=config["random_state"],
    eval_metric="mlogloss"
)

with mlflow.start_run(run_name="XGBoost_Balanced"):

    xgb3.fit(X_train, y_train_encoded)

    xgb3_preds = xgb3.predict(X_test)

    xgb3_probs = xgb3.predict_proba(X_test)

    xgb3_accuracy = accuracy_score(
        y_test_encoded,
        xgb3_preds
    )

    xgb3_f1 = f1_score(
        y_test_encoded,
        xgb3_preds,
        average="weighted"
    )

    xgb3_top3_accuracy = top_k_accuracy_score(
        y_test_encoded,
        xgb3_probs,
        k=3
    )

    mlflow.log_param("model", "XGBoost_Balanced")
    mlflow.log_param("n_estimators", 500)
    mlflow.log_param("max_depth", 8)
    mlflow.log_param("learning_rate", 0.05)
    mlflow.log_param("subsample", 0.8)
    mlflow.log_param("colsample_bytree", 0.8)

    mlflow.log_metric(
        "accuracy",
        xgb3_accuracy
    )

    mlflow.log_metric(
        "f1_score",
        xgb3_f1
    )

    mlflow.log_metric(
        "top3_accuracy",
        xgb3_top3_accuracy
    )

    print(
        "XGBoost Balanced Accuracy:",
        xgb3_accuracy
    )

    print(
        "XGBoost Balanced F1:",
        xgb3_f1
    )

    print(
        "XGBoost Balanced Top-3 Accuracy:",
        xgb3_top3_accuracy
    )

    print(
        "XGBoost Balanced metrics logged."
    )