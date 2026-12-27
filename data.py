"""Load and prepare the patient data."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMBERS = ["age", "avg_glucose_level", "bmi"]
YES_NO = ["hypertension", "heart_disease"]
CATEGORIES = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUMBERS + YES_NO + CATEGORIES
TARGET = "stroke"


def load_data(path="data/stroke.csv"):
    """Return the features and the stroke label for adult patients.

    Children are left out. Only two of them had a stroke, so they are easy
    "no stroke" answers that would make the scores look better than they are.
    """
    table = pd.read_csv(path)
    table = table[table["age"] >= 18]
    table = table[table["gender"] != "Other"]  # a single patient
    table = table.reset_index(drop=True)
    return table[FEATURES], table[TARGET]


def make_preprocessor(n_features=10):
    """Fill gaps, scale numbers, encode categories, keep the most useful columns.

    It is fitted on training patients only, so nothing leaks from the test set.
    """
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    columns = ColumnTransformer(
        [
            ("numbers", numbers, NUMBERS),
            ("yes_no", "passthrough", YES_NO),
            ("categories", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CATEGORIES),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(columns, SelectKBest(f_classif, k=n_features))
