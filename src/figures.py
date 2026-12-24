"""Figures du README : exemples de cycles et matrice de confusion.

Usage :
    python src/figures.py --data data/Waveforms --metrics results/metrics.json
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import CLASSES, PMUS_THRESHOLD, find_breaths, label_breath

TITLES = {"None": "Synchrone (None)", "Premature": "Cyclage prématuré", "Delayed": "Cyclage tardif"}


def plot_examples(folder, out):
    """Premier cycle rencontré de chaque classe, avec un effort bien visible."""
    examples = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        df = pd.read_csv(path)
        if "pmus" not in df.columns:
            continue
        time, pmus = df["time"].to_numpy(), df["pmus"].to_numpy()
        for start, end, _ in find_breaths(df["flow"].to_numpy()):
            label = label_breath(time, pmus, start, end)
            if label not in examples and start > 60 and pmus[start:end].min() < -3:
                examples[label] = (df, start, end)
        if len(examples) == len(CLASSES):
            break
    fig, axes = plt.subplots(3, 3, figsize=(11, 6), sharex="col", sharey="row")
    signals = (("flow", "Débit (L/s)", "#1f5fa8"), ("paw", "Paw (cmH2O)", "#b5442e"),
               ("pmus", "Pmus (cmH2O)", "#2f7d4f"))
    for column, label in enumerate(CLASSES):
        df, start, end = examples[label]
        window = df.iloc[start - 60:end + 150]
        t = window["time"] - df["time"].iloc[start]
        for row, (name, ylabel, color) in enumerate(signals):
            ax = axes[row, column]
            ax.plot(t, window[name], color=color)
            ax.axvline((end - start) / 100, color="black", linestyle="--", linewidth=1)
            ax.grid(alpha=0.3)
            if column == 0:
                ax.set_ylabel(ylabel)
        axes[2, column].axhline(PMUS_THRESHOLD, color="gray", linestyle=":", linewidth=1)
        axes[0, column].set_title(TITLES[label])
        axes[2, column].set_xlabel("Temps depuis le début du cycle (s)")
    fig.suptitle("Tirets : fin de l'insufflation. Pointillés : seuil d'effort du patient.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def plot_confusion(metrics, out):
    """Matrice moyenne sur les graines, en pourcentage de la vraie classe."""
    matrices = [np.array(r["confusion_matrix"], float) for r in metrics["runs"]]
    matrix = np.mean([m / m.sum(axis=1, keepdims=True) for m in matrices], axis=0)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{matrix[i, j]:.1%}", ha="center", va="center",
                    color="white" if matrix[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Waveforms")
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    plot_examples(args.data, os.path.join(args.out, "exemples.png"))
    with open(args.metrics, encoding="utf-8") as f:
        plot_confusion(json.load(f), os.path.join(args.out, "confusion.png"))
