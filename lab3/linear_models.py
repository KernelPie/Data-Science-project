"""Линейная и логистическая регрессия с пакетным градиентным спуском."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучите собственную линейную регрессию на train и верните прогноз для test."""
    scaler = StandardScaler()
    train = scaler.fit_transform(np.asarray(data.train_features, dtype=float))
    target = np.asarray(data.train_target, dtype=float).ravel()
    weights = np.zeros(train.shape[1])
    bias = float(target.mean())
    loss_history = []

    for _ in range(data.epochs):
        residual = train @ weights + bias - target
        weights -= data.learning_rate * (2 / len(target)) * (train.T @ residual)
        bias -= data.learning_rate * 2 * residual.mean()
        updated_residual = train @ weights + bias - target
        loss_history.append(float(np.mean(updated_residual**2)))

    weights = weights / scaler.scale_
    bias = float(bias - scaler.mean_ @ weights)
    predictions = np.asarray(data.test_features, dtype=float) @ weights + bias
    return RegressionResult(weights, bias, loss_history, predictions)


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучите собственный логистический классификатор с бинарной кросс-энтропией."""
    scaler = StandardScaler()
    train = scaler.fit_transform(np.asarray(data.train_features, dtype=float))
    target = np.asarray(data.train_target, dtype=float).ravel()
    weights = np.zeros(train.shape[1])
    bias = 0.0
    loss_history = []

    for _ in range(data.epochs):
        logits = train @ weights + bias
        residual = expit(logits) - target
        weights -= data.learning_rate * (train.T @ residual) / len(target)
        bias -= data.learning_rate * residual.mean()

        updated_logits = train @ weights + bias
        signed_logits = (1 - 2 * target) * updated_logits
        loss_history.append(float(np.logaddexp(0, signed_logits).mean()))

    weights = weights / scaler.scale_
    bias = float(bias - scaler.mean_ @ weights)
    probabilities = expit(np.asarray(data.test_features, dtype=float) @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)
    return ClassificationResult(weights, bias, loss_history, probabilities, predictions)


def classification_metrics(target, probabilities, predictions) -> ClassificationMetrics:
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(target, probabilities)),
        accuracy=float(accuracy_score(target, predictions)),
        precision=float(precision_score(target, predictions, zero_division=0)),
        recall=float(recall_score(target, predictions, zero_division=0)),
        f1=float(f1_score(target, predictions, zero_division=0)),
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Оцените библиотечные Logistic Regression, Decision Tree и KNN на одном split."""
    train = np.asarray(data.train_features, dtype=float)
    test = np.asarray(data.test_features, dtype=float)
    train_target = np.asarray(data.train_target).ravel()
    test_target = np.asarray(data.test_target).ravel()
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "decision_tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=42),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(5, len(train)))),
    }
    results = {}
    for name, model in models.items():
        model.fit(train, train_target)
        probabilities = model.predict_proba(test)[:, list(model.classes_).index(1)]
        results[name] = classification_metrics(test_target, probabilities, model.predict(test))
    return BaselineComparisonResult(**results)
