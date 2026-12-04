"""Анализ таблицы пассажиров Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    """Посчитайте пропуски, возраст, выживаемость и наибольшие тарифы."""
    passengers = pd.read_csv(data.csv_path)
    by_class = passengers.groupby("Pclass")
    return TitanicSummary(
        row_count=len(passengers),
        missing_by_column={column: int(count) for column, count in passengers.isna().sum().items()},
        adults_over_30_count=int(passengers["Age"].gt(30).sum()),
        mean_age_by_pclass={int(key): float(value) for key, value in by_class["Age"].mean().items()},
        survival_rate_by_pclass={
            int(key): float(value) for key, value in by_class["Survived"].mean().items()
        },
        highest_fares=passengers["Fare"].nlargest(5).astype(float).tolist(),
    )
