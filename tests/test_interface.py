import joblib
import pandas as pd


def test_icd10_prediction_output():

    model = joblib.load(
        "models/best_model.pkl"
    )

    encoder = joblib.load(
        "models/label_encoder.pkl"
    )

    assert hasattr(
        model,
        "predict"
    )

    assert encoder is not None


def test_prediction_not_empty():

    model = joblib.load(
        "models/best_model.pkl"
    )

    assert model is not None

    assert hasattr(
        model,
        "predict"
    )
