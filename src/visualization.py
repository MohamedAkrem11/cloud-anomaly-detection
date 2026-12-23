"""Plot helpers. Every figure is saved in reports/figures."""
import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid")


def save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=120, bbox_inches="tight")
    return fig


def grid(df: pd.DataFrame, kind: str, name: str, title: str):
    """Histogram, box or violin plot for each numeric column."""
    cols = list(df.select_dtypes("number").columns)
    rows = math.ceil(len(cols) / 4)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3 * rows), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        data = df[col].dropna()
        if kind == "hist":
            sns.histplot(data, bins=40, kde=True, ax=ax)
        elif kind == "box":
            sns.boxplot(x=data, ax=ax)
        else:
            sns.violinplot(x=data, ax=ax)
        ax.set_title(col)
    for ax in axes.flat[len(cols):]:
        ax.remove()
    fig.suptitle(title, y=1.0)
    return save(fig, name)


def heatmap(matrix: pd.DataFrame, name: str, title: str, fmt: str = ".2f"):
    size = max(6, 0.6 * len(matrix))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(matrix, annot=len(matrix) <= 20, fmt=fmt, cmap="vlag", ax=ax)
    ax.set_title(title)
    return save(fig, name)
