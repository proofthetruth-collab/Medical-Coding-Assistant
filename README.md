# Medical Coding Assistant

An EHR-based machine learning project that recommends likely ICD-10 diagnosis codes from structured patient data. The project combines demographic, medication, laboratory, and diagnosis data, trains several classifiers, records experiments, and exposes simple command-line interfaces for model review and patient-description based demonstrations.

> **Clinical safety notice:** This repository is a prototype for data science and software demonstration. It is not a medical device, a source of clinical advice, or a replacement for qualified human coders or clinicians. Coding suggestions must be reviewed against the full medical record, coding guidelines, payer rules, and applicable clinical documentation.

## What the project does successfully

### 1. Integrates multiple EHR data sources

The project starts with five source CSV datasets:

| Source | Records | Columns | Purpose |
|---|---:|---:|---|
| `ehr_data/patients.csv` | 100,000 | 28 | Demographics, vital signs, lifestyle factors, insurance, and existing condition flags |
| `ehr_data/diagnoses.csv` | 274,592 | 8 | ICD-10 outcomes and visit history |
| `ehr_data/medications.csv` | 364,174 | 10 | Medication, dosing, indication, and adherence information |
| `ehr_data/lab_results.csv` | 2,827,722 | 10 | Laboratory test values, units, and abnormal flags |
| `ehr_data/outcomes.csv` | 11,001 | 12 | Hospital outcome data |

The EDA notebook profiles these datasets and confirms their schemas and key relationships. All tables are joined by `patient_id`.

### 2. Builds a unified analytical dataset

`src/feature_engineering.py`:

- Links each patient's diagnosis record to demographic and clinical features.
- Counts medications per patient.
- Creates medication flags for statins, blood-pressure medications, and diabetes medications.
- Selects eight important laboratory tests.
- Keeps the latest value for each selected test and pivots laboratory results into patient-level columns.
- Left-joins the engineered features to the patient and diagnosis data.
- Fills missing engineered values with zero and writes `ehr_data/processed/processed_dataset.csv`.

The generated processed dataset contains 274,592 rows and 41 columns.

### 3. Prevents direct target leakage

`src/preprocess.py` removes the patient identifier and the primary ICD-10 target before training. It also excludes 15 diagnosis-flag columns that repeat known diagnoses in the patient table. This is a useful protection against learning from fields that directly reveal the target.

Categorical fields are converted into numeric features with one-hot encoding. The preprocessing step creates an 80/20 stratified train/test split and writes the final datasets under `ehr_data/processed/`.

| Split | Feature rows | Columns |
|---|---:|---:|
| Training | 219,673 | 32 |
| Test | 54,919 | 32 |

### 4. Compares multiple ML approaches

`src/train.py` trains and compares:

- Logistic Regression
- Random Forest
- XGBoost with 100 estimators and depth 6
- XGBoost with 200 estimators and depth 10
- An additional balanced XGBoost configuration

The script calculates accuracy and weighted F1, and XGBoost runs also calculate Top-3 accuracy. It logs parameters and metrics to MLflow and saves:

- `models/best_model.pkl`
- `models/label_encoder.pkl`
- `models/experiment_comparison.csv`

The recorded comparison currently shows the strongest result for the XGBoost Depth 10 run:

| Metric | Recorded value |
|---|---:|
| Top-3 accuracy | 79.22% |
| Accuracy | 37.84% |
| Weighted F1 | 36.61% |

Top-3 accuracy is an appropriate operational metric for this prototype because a small set of recommendations can present multiple clinically plausible ICD-10 choices to a human reviewer. The exact match accuracy remains significantly lower, reflecting the large and highly imbalanced coding task.

### 5. Produces ICD-10 recommendations

`src/predict.py` loads the saved model and label encoder, predicts probabilities for a test patient, and returns up to three codes with confidence scores. It also translates known codes into descriptions and identifies selected clinical threshold indicators.

`src/llm_interface.py` provides an interactive command-line demonstration. It reads a natural-language description, recognizes a limited set of keywords, adjusts a test patient's values, and returns Top-3 model recommendations and a short explanation.

Supported demonstration keywords include obesity, hypertension/high blood pressure, diabetes, cholesterol, and anxiety.

### 6. Uses experiment and data versioning

- **MLflow** tracks experiments locally through `mlflow.db` and can expose a UI on `127.0.0.1:5000`.
- **DVC** tracks the `ehr_data` directory through `ehr_data.dvc`.
- The DVC configuration identifies an S3 remote for retrieving or publishing versioned data.
- `models/experiment_comparison.csv` preserves a comparison of run results.

### 7. Is covered by automated tests

The existing pytest suite passes end to end:

```text
9 passed
```

The tests verify:

- The model and label encoder can be loaded.
- Test-set predictions are produced.
- Predictions decode into string ICD-10 codes.
- The processed dataset exists and has no missing values.
- The target column exists.
- Training and test feature/label files exist.

## Repository structure

```text
medical-coding-assistant/
├── configs/
│   └── config.yaml
├── ehr_data/
│   ├── *.csv                    # Source and processed datasets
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
├── ehr_data.dvc
└── mlflow.db
```

## Setup

Run commands from the repository root.

### Install dependencies

Install the pinned project dependencies:

```bash
python -m pip install -r requirements.txt
```

### Retrieve versioned data

When AWS credentials and access to the configured S3 bucket are available:

```bash
dvc pull
```

The data is also tracked by Git through `ehr_data.dvc`; locally available files are used without another download.

## Running the workflow

### 1. Explore the data

Open `notebooks/01_eda.ipynb` in Jupyter:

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

The interface is rule-based rather than a generative LLM; it detects explicit keywords and modifies selected values before XGBoost generates recommendations.

### 9. Run tests

```bash
pytest -q
```

## Key implementation details

- The train/test split uses `random_state=42` and stratification on the ICD-10 target.
- Feature values are one-hot encoded with `drop_first=True`.
- 15 known diagnosis fields are removed as leakage candidates.
- XGBoost is trained on integer-encoded labels and predictions are decoded with `LabelEncoder`.
- The selected saved model is XGBoost depth 10 with 200 estimators.
- The interactive interface currently uses the first test-patient row as a base patient and modifies only fields named by detected keywords.

## Recommended improvements

The project has a strong end-to-end foundation, but the following improvements would make it more reliable and production-oriented:

1. **Replace the keyword interface with grounded language understanding**
   - Parse natural-language text with structured extraction rather than substring matching.
   - Generate no recommendation for unsupported or ambiguous text.
   - Ground outputs in selected evidence and explain which record fields influenced each code.

2. **Create a real, reusable inference API**
   - Build a FastAPI or Flask service for validated patient-feature input.
   - Reintroduce a training/inference preprocessing transformer instead of hard-coding test-row updates.
   - Add schema validation, versioned model loading, and health/readiness endpoints.

3. **Improve model selection and validation**
   - Use stratified cross-validation or a held-out temporal split.
   - Tune hyperparameters with a complete search.
   - Report class-level precision, recall, F1, calibration, and Top-k accuracy.
   - Compare macro and weighted metrics rather than weighted F1 alone.

4. **Resolve class imbalance**
   - Analyze class frequency and rare-code support.
   - Group or hierarchically model ICD-10 families.
   - Experiment with class weighting, focal loss, sampling, or multi-stage classification.

5. **Strengthen leakage and feature auditing**
   - Replace manual leakage lists with pipeline-level feature allowlists.
   - Confirm no direct target fields or future information enter the model.
   - Document each feature's source date and EHR availability.

6. **Package the preprocessing pipeline**
   - Fit encoders only on training data.
   - Save preprocessing and model artifacts together.
   - Prevent mismatched columns or unseen categorical values from silently changing predictions.

7. **Improve reproducibility and configuration**
   - Add a pinned `requirements.txt`, `environment.yml`, or modern Python project configuration.
   - Move paths, model parameters, MLflow settings, thresholds, and S3 configuration into `config.yaml`.
   - Add a complete one-command setup and pipeline runner.

8. **Expand tests**
   - Validate exact output shapes and probability sums.
   - Add prediction consistency tests across repeated runs.
   - Test preprocessing, missing values, unseen categories, and empty or malformed descriptions.
   - Add CI to run tests, linting, and notebook validation automatically.

9. **Strengthen MLflow quality**
   - Register the winning model and log preprocessing metadata.
   - Log test datasets, plots, confusion matrices, and model signatures.
   - Add model-stage promotion and reproducible artifact links.

10. **Add responsible AI and clinical governance**
    - Report confidence calibration and uncertainty.
    - Apply a minimum confidence threshold.
    - Define monitoring for drift, data quality, and subgroup performance.
    - Document human review, audit logging, privacy controls, access control, and regulatory requirements.
