import joblib
import pandas as pd


def test_icd10_prediction_output():

    model = joblib.load(
        "models/best_model.pkl"
    )

    encoder = joblib.load(
        "models/label_encoder.pkl"
    )

    X_test = pd.read_csv(
        "ehr_data/processed/X_test.csv"
    )

    prediction = model.predict(
        X_test.head(1)
    )

    decoded = encoder.inverse_transform(
        prediction
    )

    assert isinstance(
        decoded[0],
        str
    )


def test_prediction_not_empty():

    model = joblib.load(
        "models/best_model.pkl"
    )

    X_test = pd.read_csv(
        "ehr_data/processed/X_test.csv"
    )

    prediction = model.predict(
        X_test.head(1)
    )

    assert prediction is not None