## LLM-Powered ICD-10 Coding Assistant Using EHR Data

## Demo Video

https://1drv.ms/v/c/8217ff975a32be97/IQBJL5FPjhAeSJ8WAfbRS9_FAYFjj4NDzzuzqSQK9L2wwuc?e=k0tAk2

# Project Overview
This project develops an end-to-end machine learning and MLOps pipeline that predicts ICD-10 diagnosis codes using Electronic Health Record (EHR) data. The system includes feature engineering, experiment tracking, automated testing, CI/CD, Docker containerization, and a natural-language coding assistant.

**Problem Statement**
Accurate ICD-10 coding is important for healthcare documentation, billing, and clinical reporting. This project explores how machine learning and natural-language processing can support diagnosis-code recommendation from patient data.

An EHR-based machine learning project that recommends likely ICD-10 diagnosis codes from structured patient data. The project combines demographic, medication, laboratory, and diagnosis data, trains several classifiers, records experiments, and provides command-line interfaces for model review and patient-description demonstrations.

> **Clinical safety notice:** This repository is a prototype for data science and software demonstration. It is not a medical device, a source of clinical advice, or a replacement for qualified human coders or clinicians. Coding suggestions must be reviewed against the full medical record, coding guidelines, payer rules, and applicable clinical documentation.

## Features

- Integrates patient, diagnosis, medication, laboratory, and outcome datasets.
- Engineers patient-level features and creates a unified analytical dataset.
- Removes direct target and known-diagnosis leakage fields before training.
- Compares logistic regression, random forest, and XGBoost configurations.
- Tracks experiments with MLflow and datasets/artifacts with DVC.
- Generates Top-3 ICD-10 recommendations with confidence scores.
- Includes a rule-based interactive interface for demonstration purposes.
- Supports local execution and Docker container execution.
- Runs automated tests through GitHub Actions on pushes and pull requests.

## Project status

The project is an end-to-end prototype. The recorded comparison currently identifies XGBoost depth 10 as the strongest saved model:

| Metric | Recorded value |
|---|---:|
| Top-3 accuracy | 79.22% |
| Accuracy | 37.84% |
| Weighted F1 | 36.61% |

Top-3 accuracy is used because a small set of recommendations can present multiple clinically plausible ICD-10 choices for human review. Exact-match accuracy is substantially lower because this is a large, highly imbalanced coding task.

## Data pipeline

### Source datasets

The project starts with five source CSV datasets:

| Source | Records | Columns | Purpose |
|---|---:|---:|---|
| `ehr_data/patients.csv` | 100,000 | 28 | Demographics, vital signs, lifestyle factors, insurance, and existing condition flags |
| `ehr_data/diagnoses.csv` | 274,592 | 8 | ICD-10 outcomes and visit history |
| `ehr_data/medications.csv` | 364,174 | 10 | Medication, dosing, indication, and adherence information |
| `ehr_data/lab_results.csv` | 2,827,722 | 10 | Laboratory test values, units, and abnormal flags |
| `ehr_data/outcomes.csv` | 11,001 | 12 | Hospital outcome data |

All tables are joined by `patient_id`. The EDA notebook is at `notebooks/01_eda.ipynb`.

### Feature engineering

`src/feature_engineering.py`:

- Links diagnosis records with demographic and clinical features.
- Counts medications per patient.
- Creates statin, blood-pressure medication, and diabetes medication flags.
- Selects eight important laboratory tests.
- Keeps the latest value for each selected test and pivots it into patient-level columns.
- Left-joins engineered features to patient and diagnosis data.
- Fills missing engineered values with zero.
- Writes `ehr_data/processed/processed_dataset.csv`.

The generated processed dataset contains 274,592 rows and 41 columns.

### Preprocessing and leakage protection

`src/preprocess.py`:

- Removes the patient identifier and primary ICD-10 target.
- Excludes 15 diagnosis-flag columns that repeat known diagnoses in the patient table.
- Applies one-hot encoding to categorical fields.
- Creates an 80/20 stratified train/test split with `random_state=42`.
- Writes processed feature and target files under `ehr_data/processed/`.

| Split | Feature rows | Columns |
|---|---:|---:|
| Training | 219,673 | 32 |
| Test | 54,919 | 32 |

## Models

`src/train.py` trains and compares:

- Logistic Regression
- Random Forest
- XGBoost with 100 estimators and depth 6
- XGBoost with 200 estimators and depth 10
- An additional balanced XGBoost configuration

Training computes accuracy and weighted F1 and calculates Top-3 accuracy for XGBoost runs. Results and experiment metadata are logged to MLflow.

Saved artifacts:

- `models/best_model.pkl`
- `models/label_encoder.pkl`
- `models/experiment_comparison.csv`

Training hyperparameters for the project are stored in `configs/config.yaml`, including:

- Random state
- Logistic regression settings
- Random forest settings
- XGBoost settings

This keeps model configuration outside the source code and makes pipeline runs easier to reproduce and adjust.

## Prediction interfaces

`src/predict.py` loads the saved model and label encoder, predicts probabilities for a test patient, and returns up to three ICD-10 codes with confidence scores. It also translates known codes into descriptions and identifies selected clinical threshold indicators.

`src/llm_interface.py` provides an interactive command-line demonstration. It reads a natural-language description, recognizes a limited set of keywords, adjusts a test patient's values, and returns Top-3 model recommendations with a short explanation.

Supported demonstration keywords include obesity, hypertension/high blood pressure, diabetes, cholesterol, and anxiety.

The interface is rule-based rather than a generative LLM. It does not infer unsupported conditions or replace a clinician or certified medical coder.

## Experiment and data versioning

- **MLflow** tracks experiments locally through `mlflow.db` and exposes a UI at `127.0.0.1:5000`.
- **DVC** tracks versioned data through `ehr_data.dvc`.
- The DVC configuration identifies an S3 remote for retrieving or publishing versioned data.
- `models/experiment_comparison.csv` preserves a comparison of run results.

## Repository structure

```text
medical-coding-assistant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   └── config.yaml
├── ehr_data/
│   ├── *.csv
│   └── processed/
├── models/
│   ├── best_model.pkl
│   ├── label_encoder.pkl
│   └── experiment_comparison.csv
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   ├── llm_interface.py
│   └── compare_experiments.py
├── tests/
├── Dockerfile
├── .dockerignore
├── ehr_data.dvc
├── mlflow.db
└── requirements.txt
```

## Setup

Run local commands from the repository root.

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a Python 3.11 environment, create and activate a virtual environment before installation:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Then install the requirements as shown above.

### Retrieve versioned data

When AWS credentials and access to the configured S3 bucket are available:

```bash
dvc pull
```

The data is also represented by `ehr_data.dvc`; locally available files can be used without another download.

## Run the workflow

### 1. Explore the data

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 2. Engineer features

```bash
python src/feature_engineering.py
```

### 3. Create the train/test split

```bash
python src/preprocess.py
```

### 4. Start MLflow

In a separate terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` to review run parameters and metrics.

### 5. Train the models

```bash
python src/train.py
```

This trains all model variants and saves the depth-10 XGBoost model as the selected artifact.

### 6. Compare experiments

While the MLflow server is running:

```bash
python src/compare_experiments.py
```

The comparison is written to `models/experiment_comparison.csv`.

### 7. Run a test-patient demonstration

```bash
python src/predict.py
```

### 8. Try the interactive interface

```bash
python src/llm_interface.py
```

Example input:

```text
Patient has obesity, hypertension, diabetes, and high cholesterol.
```

## Docker

The repository includes a Docker image that uses Python 3.11 and installs the dependencies from `requirements.txt`.

Build the image:

```bash
docker build -t medical-coding-assistant .
```

Run the interactive demonstration:

```bash
docker run --rm -it medical-coding-assistant
```

The Docker container starts `src/llm_interface.py` by default. Mount a local working directory if you need to preserve or inspect data and generated artifacts outside the container.

## Automated testing

Run the test suite locally:

```bash
pytest -q
```

The tests verify:

- The model and label encoder can be loaded.
- Test-set predictions are produced.
- Predictions decode into string ICD-10 codes.
- The processed dataset exists and has no missing values.
- Training and test feature/label files exist.
- Interactive interface behavior remains compatible with DVC-managed data.

GitHub Actions runs the same requirements installation and `pytest -v` test command for pushes and pull requests targeting `main`. The CI workflow uses Python 3.11.

## Key implementation details

- The train/test split uses `random_state=42` and stratification on the ICD-10 target.
- Categorical values are one-hot encoded with `drop_first=True`.
- 15 known diagnosis fields are removed as leakage candidates.
- XGBoost is trained on integer-encoded labels and predictions are decoded with `LabelEncoder`.
- The selected saved model is XGBoost depth 10 with 200 estimators.
- Training parameters are read from `configs/config.yaml`.
- The Docker image runs on Python 3.11.
- The interactive interface currently uses the first test-patient row as a base patient and modifies only fields named by detected keywords.

## Recommended improvements

1. Replace the keyword interface with grounded language understanding and reject unsupported or ambiguous text.
2. Build a validated inference API for reusable, versioned model serving.
3. Use stratified cross-validation or a held-out temporal split.
4. Report class-level precision, recall, F1, calibration, and Top-k accuracy.
5. Address class imbalance with class weighting, hierarchical modeling, or improved sampling.
6. Replace manual leakage lists with pipeline-level feature allowlists.
7. Fit and save preprocessing and model artifacts together to prevent training/inference mismatch.
8. Expand tests for preprocessing, unseen categories, malformed descriptions, and probability shapes.
9. Register the winning model and log preprocessing metadata, test datasets, plots, and model signatures in MLflow.
10. Add drift, calibration, subgroup-performance, privacy, audit, access-control, and clinical-review controls.
