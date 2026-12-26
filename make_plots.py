#!/usr/bin/env python3
"""Draw the two figures used in the README.

Input (written by train.py):
    results/metrics.json
    results/test_predictions.csv

Output:
    results/confusion_matrix.png     counts on the held-out test set
    results/model_comparison.png     5-fold CV macro F1 for the three models

Run:
    python make_plots.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed, write files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def plot_confusion_matrix(metrics: dict, predictions: pd.DataFrame) -> None:
    labels = [0, 1]
    matrix = confusion_matrix(
        predictions["true_label"], predictions["predicted_label"], labels=labels
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    names = ["negative", "positive"]
    ax.set_xticks(labels, names)
    ax.set_yticks(labels, names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(
        f"{metrics['test']['model']} on the held-out test set\n"
        f"accuracy {metrics['test']['accuracy']:.4f}, n={metrics['test']['n_test']:,}",
        fontsize=10,
    )

    # Write the count in every cell, in black or white depending on the colour.
    threshold = matrix.max() / 2.0
    for row in labels:
        for col in labels:
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=12,
            )

    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(metrics: dict) -> None:
    names = list(metrics["cross_validation"].keys())
    means = [metrics["cross_validation"][n]["f1_macro"]["mean"] for n in names]
    stds = [metrics["cross_validation"][n]["f1_macro"]["std"] for n in names]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(names, means, yerr=stds, capsize=5, color="#4c72b0")
    ax.set_ylabel("macro F1 (5-fold CV)")
    lower = min(means) - 0.05
    # The differences between the models are small, so the axis is cut short.
    # Say so in the title instead of hiding it.
    ax.set_title(
        f"Model comparison on the training split (y-axis starts at {lower:.2f})"
    )
    ax.set_ylim(lower, 1.0)
    ax.axhline(
        metrics["test"]["f1_macro"],
        color="grey",
        linestyle="--",
        linewidth=1,
        label=f"chosen model on test ({metrics['test']['f1_macro']:.4f})",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + 0.005,
            f"{mean:.4f}",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    plot_confusion_matrix(metrics, predictions)
    plot_model_comparison(metrics)
    print("Wrote results/confusion_matrix.png and results/model_comparison.png")


if __name__ == "__main__":
    main()
