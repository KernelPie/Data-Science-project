"""Воспроизводимый запуск моделей на датасетах лабораторной."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    classification_metrics,
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)

ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 42
TEST_SIZE = 0.2


def main() -> None:
    students = pd.read_csv(ROOT / "Student_Performance.csv")
    student_target = students.pop("Performance Index")
    students["Extracurricular Activities"] = students["Extracurricular Activities"].map(
        {"No": 0, "Yes": 1}
    )
    x_train, x_test, y_train, y_test = train_test_split(
        students, student_target, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    regression_data = RegressionInput(x_train, y_train, x_test, y_test)
    regression = train_linear_regression(regression_data)
    test_mse = float(mean_squared_error(y_test, regression.predictions))
    print(f"MSE на train после 1 и {regression_data.epochs} шагов: "
          f"{regression.loss_history[0]:.6f}, {regression.loss_history[-1]:.6f}")

    credit = pd.read_csv(ROOT / "german.csv", sep=";")
    credit_target = credit.pop("Creditability")
    x_train, x_test, y_train, y_test = train_test_split(
        credit, credit_target, test_size=TEST_SIZE, random_state=RANDOM_SEED,
        stratify=credit_target,
    )
    classification_data = ClassificationInput(x_train, y_train, x_test, y_test)
    own = train_logistic_classifier(classification_data)
    own_metrics = classification_metrics(y_test, own.probabilities, own.predictions)
    baselines = compare_classical_models(classification_data)
    print(f"BCE на train после 1 и {classification_data.epochs} шагов: "
          f"{own.loss_history[0]:.6f}, {own.loss_history[-1]:.6f}")

    results = {
        "linear_regression": {"test_mse": test_mse},
        "classification": {"own_logistic": asdict(own_metrics), **asdict(baselines)},
    }
    payload = json.dumps(results, indent=2, allow_nan=False)
    (ROOT / "experiment_results.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
