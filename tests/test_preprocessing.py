import pandas as pd
import os


def test_feature_engineering_file_exists():

    assert os.path.exists(
        "src/feature_engineering.py"
    )


def test_preprocess_file_exists():

    assert os.path.exists(
        "src/preprocess.py"
    )


def test_train_file_exists():

    assert os.path.exists(
        "src/train.py"
    )


def test_data_versioning_exists():

    assert os.path.exists(
        "ehr_data.dvc"
    )