import joblib
import pandas as pd


def test_model_loads():

    model = joblib.load(
        "models/best_model.pkl"
    )

    assert model is not None


def test_label_encoder_loads():

    encoder = joblib.load(
        "models/label_encoder.pkl"
    )

    assert encoder is not None


def test_prediction_runs():

    model = joblib.load(
        "models/best_model.pkl"
    )

    assert hasattr(
        model,
        "predict"
    )