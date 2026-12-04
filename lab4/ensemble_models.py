"""Классификация German Credit с помощью ансамблей."""

from functools import partial

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult

SELECTED_MODEL = "Soft Voting (GB + Logistic Regression)"


def _categorical_columns(features):
    return [
        column
        for column in range(features.shape[1])
        if len(np.unique(features[np.isfinite(features[:, column]), column])) <= 12
    ]


def make_candidates(random_seed: int) -> dict:
    """Верните проверяемые ансамбли с одинаковой подготовкой признаков."""
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessing = ColumnTransformer(
        [("categories", categorical, _categorical_columns)],
        remainder=SimpleImputer(strategy="median"),
    )
    forest = partial(
        RandomForestClassifier, n_estimators=250, min_samples_leaf=4,
        max_features="sqrt", random_state=random_seed, n_jobs=1,
    )
    boosting = partial(
        GradientBoostingClassifier, n_estimators=160, learning_rate=0.04,
        min_samples_leaf=12, subsample=0.85, random_state=random_seed,
    )
    estimators = {
        "Random Forest": forest(),
        "Gradient Boosting (depth=1)": boosting(max_depth=1),
        "Gradient Boosting (depth=2)": boosting(max_depth=2),
        "Gradient Boosting (depth=3)": boosting(max_depth=3),
        "Soft Voting (RF + GB)": VotingClassifier(
            [("rf", forest()), ("gb", boosting(max_depth=2))],
            voting="soft",
        ),
    }
    candidates = {
        name: make_pipeline(clone(preprocessing), estimator)
        for name, estimator in estimators.items()
    }
    candidates["Gradient Boosting (ordinal codes)"] = make_pipeline(
        SimpleImputer(strategy="median"), boosting(max_depth=3),
    )
    linear_preprocessing = ColumnTransformer(
        [("categories", clone(categorical), _categorical_columns)],
        remainder=make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
    )
    candidates["Soft Voting (GB + Logistic Regression)"] = VotingClassifier(
        [
            ("gb", make_pipeline(clone(preprocessing), boosting(max_depth=3))),
            ("logistic", make_pipeline(
                linear_preprocessing, LogisticRegression(C=0.2, max_iter=1000),
            )),
        ],
        voting="soft",
    )
    return candidates


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучите выбранный ансамбль на train и посчитайте итоговые метрики на test."""
    model = make_candidates(data.random_seed)[SELECTED_MODEL]
    train = np.asarray(data.train_features, dtype=float)
    train_target = np.asarray(data.train_target).ravel()
    test = np.asarray(data.test_features, dtype=float)
    test_target = np.asarray(data.test_target).ravel()

    model.fit(train, train_target)
    probabilities = model.predict_proba(test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    return EnsembleResult(
        model_name=SELECTED_MODEL,
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(test_target, probabilities)),
        accuracy=float(accuracy_score(test_target, predictions)),
        precision=float(precision_score(test_target, predictions, zero_division=0)),
        recall=float(recall_score(test_target, predictions, zero_division=0)),
        f1=float(f1_score(test_target, predictions, zero_division=0)),
    )
