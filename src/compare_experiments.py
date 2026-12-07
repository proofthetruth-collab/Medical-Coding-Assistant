import mlflow
import pandas as pd

# Connect to MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Find experiment
experiment = mlflow.get_experiment_by_name("ICD10_Prediction")

if experiment is None:
    print("Experiment not found.")
    exit()

# Get all runs
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id]
)

# Select useful columns
results = runs[
    [
        "tags.mlflow.runName",
        "metrics.accuracy",
        "metrics.f1_score",
        "metrics.top3_accuracy"
    ]
].copy()

# Sort by F1 Score
results = results.sort_values(
    by="metrics.top3_accuracy",
    ascending=False
)

print("\n===== EXPERIMENT COMPARISON =====\n")
print(results)

# Best run
best_run = results.iloc[0]

print("\n===== BEST MODEL =====\n")

print(
    f"Run Name: "
    f"{best_run['tags.mlflow.runName']}"
)

print(
    f"Accuracy: "
    f"{best_run['metrics.accuracy']:.4f}"
)

print(
    f"F1 Score: "
    f"{best_run['metrics.f1_score']:.4f}"
)

print(
    f"Top-3 Accuracy: "
    f"{best_run['metrics.top3_accuracy']:.4f}"
)

results.to_csv(
    "models/experiment_comparison.csv",
    index=False
)

print(
    "\nComparison saved to "
    "models/experiment_comparison.csv"
)