"""Test the ensemble fairly, then train and save the final model.

    python train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from data import load_data
from model import StrokeEnsemble

MODEL_PATH = Path("model/strokesense.joblib")


def cross_validate(X, y, folds=5, seed=42):
    """Test every patient exactly once, with a model that never saw them."""
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    risks = pd.DataFrame(index=X.index)
    flagged = pd.Series(False, index=X.index)
    for fold, (train, test) in enumerate(splitter.split(X, y), start=1):
        print(f"Testing fold {fold} of {folds}")
        model = StrokeEnsemble(seed=seed).fit(X.iloc[train], y.iloc[train])
        ids = X.index[test]
        for name, risk in model.member_risks(X.loc[ids]).items():
            risks.loc[ids, name] = risk
        risks.loc[ids, "Weighted ensemble"] = model.predict_risk(X.loc[ids])
        flagged.loc[ids] = risks.loc[ids, "Weighted ensemble"] >= model.threshold
        risks.loc[ids, "fold"] = fold
    return risks, flagged


def ranking_scores(y, risks):
    """ROC AUC and average precision per model: mean and spread over the folds."""
    rows = {}
    for name in risks.columns.drop("fold"):
        folds = [(y.loc[part.index], part[name]) for _, part in risks.groupby("fold")]
        auc = [roc_auc_score(*fold) for fold in folds]
        precision = [average_precision_score(*fold) for fold in folds]
        rows[name] = {
            "roc_auc": np.mean(auc), "roc_auc_spread": np.std(auc),
            "average_precision": np.mean(precision),
        }
    return pd.DataFrame(rows).T.round(3)


def decision_scores(y, choices):
    """What happens when a yes/no answer is given."""
    rows = {
        name: {
            "accuracy": accuracy_score(y, flags),
            "strokes_caught": recall_score(y, flags),
            "warnings_that_are_right": precision_score(y, flags, zero_division=0),
            "patients_flagged": np.mean(flags),
        }
        for name, flags in choices.items()
    }
    return pd.DataFrame(rows).T.round(3)


def as_markdown(table):
    lines = ["| " + " | ".join(["", *table.columns.str.replace("_", " ")]) + " |",
             "| " + " | ".join(["---"] * (table.shape[1] + 1)) + " |"]
    lines += ["| " + " | ".join([str(name), *(f"{v:.3f}" for v in row)]) + " |" for name, row in table.iterrows()]
    return "\n".join(lines)


def main():
    X, y = load_data()
    print(f"{len(y)} adult patients, {y.sum()} with a stroke ({y.mean():.1%})")

    risks, flagged = cross_validate(X, y)
    ranking = ranking_scores(y, risks)
    decisions = decision_scores(
        y,
        {
            "StrokeSense": flagged,
            "StrokeSense with a 50% threshold": risks["Weighted ensemble"] >= 0.5,
            "Always answer 'no stroke'": pd.Series(False, index=y.index),
        },
    )
    print(f"\n{ranking}\n\n{decisions}")

    Path("results").mkdir(exist_ok=True)
    Path("results/results.md").write_text(
        "# Results\n\n"
        f"{len(y)} adult patients, {y.sum()} with a stroke ({y.mean():.1%}). "
        "Every patient was tested once, by a model that had not seen them (5-fold cross-validation).\n\n"
        f"## How well each model ranks patients by risk\n\n{as_markdown(ranking)}\n\n"
        f"## Yes/no answers\n\n{as_markdown(decisions)}\n",
        encoding="utf-8",
    )

    final = StrokeEnsemble().fit(X, y)
    final.average_risk = float(y.mean())
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    print(f"\nWeights: {final.weights}\nThreshold: {final.threshold:.3f}\nSaved {MODEL_PATH}")


if __name__ == "__main__":
    main()
