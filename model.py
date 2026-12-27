"""Weighted voting ensemble: three models vote, and better models count more."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from tensorflow import keras

from data import FEATURES, make_preprocessor


def make_network(n_inputs):
    """A small neural network. More layers would overfit this little data."""
    network = keras.Sequential(
        [
            keras.layers.Input((n_inputs,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    network.compile(optimizer=keras.optimizers.Adam(0.003), loss="binary_crossentropy")
    return network


class StrokeEnsemble:
    def __init__(self, target_recall=0.8, seed=42):
        self.target_recall = target_recall
        self.seed = seed

    def fit(self, X, y):
        # Hold back a quarter of the training patients to set the weights and threshold.
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.seed
        )
        self.preprocessor = make_preprocessor()
        fit_rows = self.preprocessor.fit_transform(X_fit, y_fit)
        val_rows = self.preprocessor.transform(X_val)
        self.average_row = fit_rows.mean(axis=0)

        self.logistic = LogisticRegression(max_iter=1000).fit(fit_rows, y_fit)
        self.forest = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, random_state=self.seed
        ).fit(fit_rows, y_fit)

        keras.utils.set_random_seed(self.seed)
        self.network = make_network(fit_rows.shape[1])
        stop_early = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
        self.network.fit(
            fit_rows, y_fit, validation_data=(val_rows, y_val),
            epochs=100, batch_size=64, callbacks=[stop_early], verbose=0,
        )

        # A model's weight is how well it ranks stroke patients first.
        votes = self._votes(val_rows)
        scores = {name: average_precision_score(y_val, vote) for name, vote in votes.items()}
        total = sum(scores.values())
        self.weights = {name: float(score / total) for name, score in scores.items()}

        # Choose the threshold that catches the target share of stroke patients.
        risk = self._combine(votes)
        self.threshold = float(np.quantile(risk[np.asarray(y_val) == 1], 1 - self.target_recall))
        return self

    def _votes(self, rows):
        return {
            "Logistic Regression": self.logistic.predict_proba(rows)[:, 1],
            "Random Forest": self.forest.predict_proba(rows)[:, 1],
            "Neural Network": self.network.predict(rows, verbose=0)[:, 0],
        }

    def _combine(self, votes):
        return sum(self.weights[name] * vote for name, vote in votes.items())

    def member_risks(self, X):
        """Risk from each model on its own."""
        return self._votes(self.preprocessor.transform(X))

    def predict_risk(self, X):
        """Combined risk, from 0 to 1."""
        return self._combine(self.member_risks(X))

    def explain(self, patient):
        """How much each feature moves this patient's risk away from the average.

        Uses the Logistic Regression member, where the effect of a feature is
        its coefficient times its value. Positive numbers raise the risk.
        """
        columns = self.preprocessor[0].get_feature_names_out()
        columns = columns[self.preprocessor[1].get_support()]
        values = self.preprocessor.transform(patient)[0]
        effects = dict.fromkeys(FEATURES, 0.0)
        for column, value, average, weight in zip(
            columns, values, self.average_row, self.logistic.coef_[0]
        ):
            feature = max((f for f in FEATURES if column.startswith(f)), key=len)
            effects[feature] += float(weight * (value - average))
        return dict(sorted(effects.items(), key=lambda item: -abs(item[1])))
