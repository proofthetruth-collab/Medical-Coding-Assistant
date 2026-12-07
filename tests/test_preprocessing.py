import pandas as pd
import os


def test_processed_data_exists():
    assert os.path.exists(
        "ehr_data/processed/processed_dataset.csv"
    )


def test_no_missing_values():

    df = pd.read_csv(
        "ehr_data/processed/processed_dataset.csv"
    )

    assert df.isnull().sum().sum() == 0


def test_target_column_exists():

    df = pd.read_csv(
        "ehr_data/processed/processed_dataset.csv"
    )

    assert "primary_icd10" in df.columns


def test_train_test_files_exist():

    assert os.path.exists(
        "ehr_data/processed/X_train.csv"
    )

    assert os.path.exists(
        "ehr_data/processed/X_test.csv"
    )

    assert os.path.exists(
        "ehr_data/processed/y_train.csv"
    )

    assert os.path.exists(
        "ehr_data/processed/y_test.csv"
    )