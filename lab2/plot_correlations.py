"""Диаграммы рассеяния и корреляционные матрицы по группам."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from correlation_tasks import FEATURES, MRI, load_brain_data

ROOT = Path(__file__).resolve().parent


def main() -> None:
    table = load_brain_data(str(ROOT / "brainsize.txt"))
    scatter, scatter_axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for index, feature in enumerate(FEATURES):
        axis = scatter_axes.flat[index]
        sns.scatterplot(
            table, x=feature, y=MRI, hue="Gender", alpha=0.8, ax=axis, legend=index == 0,
        )
    scatter_axes.flat[-1].set_axis_off()
    scatter.savefig(ROOT / "brain_scatter.png", dpi=150)
    plt.close(scatter)

    heatmaps, heatmap_axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    for index, (axis, group) in enumerate(zip(heatmap_axes, ("Female", "Male"))):
        correlation = table.loc[table["Gender"].eq(group), [*FEATURES, MRI]].corr()
        sns.heatmap(
            correlation, vmin=-1, vmax=1, center=0, cmap="vlag", square=True,
            annot=True, fmt=".2f", ax=axis, cbar=index == 1,
        )
        axis.set_title(group)
    heatmaps.savefig(ROOT / "brain_heatmaps.png", dpi=150)
    plt.close(heatmaps)


if __name__ == "__main__":
    main()
