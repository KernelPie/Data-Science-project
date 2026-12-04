"""Корреляционный анализ данных brainsize.txt."""
from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput

FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]
MRI = "MRI_Count"


def load_brain_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", na_values=["NA"])


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Вычислите корреляции Пирсона с MRI_Count для обеих групп."""
    table = load_brain_data(data.csv_path)
    women = table.loc[table["Gender"].eq("Female")]
    men = table.loc[table["Gender"].eq("Male")]
    women_correlations = women[FEATURES].corrwith(women[MRI]).to_dict()
    men_correlations = men[FEATURES].corrwith(men[MRI]).to_dict()

    scores = (
        (abs(value), feature)
        for correlations in (women_correlations, men_correlations)
        for feature, value in correlations.items()
        if pd.notna(value)
    )
    _, strongest_feature = max(scores, key=lambda item: item[0], default=(0.0, ""))

    return BrainCorrelationSummary(
        men_count=len(men),
        women_count=len(women),
        women_mri_correlation=women_correlations,
        men_mri_correlation=men_correlations,
        strongest_mri_feature=strongest_feature,
    )
