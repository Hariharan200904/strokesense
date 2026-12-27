import numpy as np
import pandas as pd
import pytest

from app import create_app
from data import CATEGORIES, FEATURES, NUMBERS, load_data, make_preprocessor
from model import StrokeEnsemble

PATIENT = {
    "age": "70", "avg_glucose_level": "180", "bmi": "31", "hypertension": "1",
    "heart_disease": "0", "gender": "Female", "ever_married": "Yes",
    "work_type": "Private", "Residence_type": "Urban", "smoking_status": "smokes",
}


@pytest.fixture(scope="module")
def patients():
    """Invented patients whose stroke risk rises with age."""
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(
        {
            "age": rng.uniform(18, 90, n),
            "avg_glucose_level": rng.uniform(60, 250, n),
            "bmi": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(18, 45, n)),
            "hypertension": rng.integers(0, 2, n),
            "heart_disease": rng.integers(0, 2, n),
            "gender": rng.choice(["Male", "Female"], n),
            "ever_married": rng.choice(["Yes", "No"], n),
            "work_type": rng.choice(["Private", "Self-employed", "Govt_job"], n),
            "Residence_type": rng.choice(["Urban", "Rural"], n),
            "smoking_status": rng.choice(["smokes", "never smoked", "formerly smoked", "Unknown"], n),
        }
    )[FEATURES]
    y = pd.Series((rng.random(n) < 0.5 * ((X["age"] - 18) / 72) ** 3).astype(int))
    return X, y


@pytest.fixture(scope="module")
def model(patients):
    ensemble = StrokeEnsemble().fit(*patients)
    ensemble.average_risk = 0.1
    return ensemble


@pytest.fixture
def client(model):
    return create_app(model).test_client()


def test_load_data_keeps_adults_only(patients, tmp_path):
    X, y = patients
    table = X.head(4).assign(stroke=y.head(4), id=range(4))
    table["age"] = [5, 17, 18, 60]
    table["gender"] = ["Male", "Male", "Female", "Other"]
    table.to_csv(tmp_path / "stroke.csv", index=False)
    loaded, _ = load_data(tmp_path / "stroke.csv")
    assert loaded["age"].tolist() == [18] and list(loaded.columns) == FEATURES


def test_preprocessor_fills_gaps_and_ignores_the_label(patients):
    X, y = patients
    rows = make_preprocessor().fit(X, y).transform(X)
    assert rows.shape == (len(X), 10) and not np.isnan(rows).any()
    assert "stroke" not in NUMBERS + CATEGORIES


def test_ensemble_is_a_weighted_average_of_its_members(model, patients):
    X = patients[0].head(20)
    assert sum(model.weights.values()) == pytest.approx(1)
    members = model.member_risks(X)
    expected = sum(model.weights[name] * members[name] for name in members)
    np.testing.assert_allclose(model.predict_risk(X), expected)
    assert ((expected >= 0) & (expected <= 1)).all()


def test_older_patient_gets_higher_risk_and_age_explains_it(model, patients):
    pair = pd.concat([patients[0].head(1)] * 2, ignore_index=True).assign(age=[25.0, 85.0])
    young, old = model.predict_risk(pair)
    assert old > young
    assert model.explain(pair.iloc[[1]])["age"] > 0 > model.explain(pair.iloc[[0]])["age"]


def test_app_shows_a_result(client):
    page = client.post("/", data=PATIENT)
    assert page.status_code == 200 and b"Estimated risk" in page.data


@pytest.mark.parametrize("change", [{"age": "12"}, {"bmi": "abc"}, {"age": "nan"}, {"gender": "<script>"}, {"smoking_status": ""}])
def test_app_rejects_bad_input(client, change):
    page = client.post("/", data={**PATIENT, **change})
    assert page.status_code == 400 and b"Estimated risk" not in page.data and b"<script>" not in page.data
