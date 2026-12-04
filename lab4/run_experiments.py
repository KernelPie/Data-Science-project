"""Сравнение моделей на train и итоговая оценка на German Credit."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from ensemble_models import SELECTED_MODEL, make_candidates, run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput

ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 42
METRICS = {
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def split_dataset() -> EnsembleInput:
    credit = pd.read_csv(ROOT / "german.csv", sep=";")
    target = credit.pop("Creditability").to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        credit.to_numpy(dtype=float), target, test_size=0.2, random_state=RANDOM_SEED,
        stratify=target,
    )
    return EnsembleInput(x_train, y_train, x_test, y_test, RANDOM_SEED)


def validate_candidates(data: EnsembleInput) -> dict:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.random_seed)
    means = {}
    for name, model in make_candidates(data.random_seed).items():
        scores = cross_validate(
            model, data.train_features, data.train_target, cv=folds, scoring=METRICS,
            error_score="raise",
        )
        means[name] = {metric: float(np.mean(scores[f"test_{metric}"])) for metric in METRICS}
        means[name]["roc_auc_std"] = float(np.std(scores["test_roc_auc"]))
    return means


def main() -> None:
    data = split_dataset()
    validation = validate_candidates(data)
    print(json.dumps(validation, indent=2))
    best_name = max(validation, key=lambda name: validation[name]["roc_auc"])
    if SELECTED_MODEL != best_name:
        raise RuntimeError(f"Ожидаемая модель по среднему ROC-AUC на CV: {best_name}")

    result = run_ensemble_experiment(data)
    final = {"model_name": result.model_name}
    final.update({metric: getattr(result, metric) for metric in METRICS})
    payload = json.dumps(final, indent=2, allow_nan=False)
    (ROOT / "experiment_results.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
