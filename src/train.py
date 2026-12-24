"""Entraînement et évaluation du CNN 1D.

Usage :
    python src/train.py --data data/cycles.npz --seeds 0 1 2 3 4

Par défaut, les simulations du test ne sont jamais vues à l'entraînement
(--split run). --split cycle mélange les cycles d'une même simulation entre les
deux ensembles, comme dans le mémoire.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from model import CNNRespiratoire
from preprocessing import CLASSES


def split_indices(y, run, mode, seed):
    if mode == "run":
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        return next(splitter.split(y, y, groups=run))
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)


def train_and_test(x, y, train, test, seed, epochs, batch_size, device):
    torch.manual_seed(seed)
    model = CNNRespiratoire(len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    x_train = torch.from_numpy(x[train]).to(device)
    y_train = torch.from_numpy(y[train]).long().to(device)
    losses = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train), device=device).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(train))
        print(f"  graine {seed}  époque {epoch + 1}/{epochs}  perte {losses[-1]:.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        chunks = torch.from_numpy(x[test]).split(1024)
        predictions = torch.cat([model(c.to(device)).argmax(1).cpu() for c in chunks]).numpy()
    return model, predictions, losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/cycles.npz")
    parser.add_argument("--split", choices=["run", "cycle"], default="run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", default="results/metrics.json")
    parser.add_argument("--save-model", help="fichier .pt pour le modèle de la 1re graine")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(args.data)
    x, y, run = data["x"], data["y"], data["run"]
    labels = list(range(len(CLASSES)))

    results = []
    for seed in args.seeds:
        train, test = split_indices(y, run, args.split, seed)
        model, predictions, losses = train_and_test(
            x, y, train, test, seed, args.epochs, args.batch_size, device)
        report = classification_report(y[test], predictions, labels=labels,
                                       target_names=CLASSES, output_dict=True, zero_division=0)
        results.append({
            "seed": seed,
            "accuracy": float(np.mean(predictions == y[test])),
            "majority_baseline": float(np.mean(y[test] == np.bincount(y[train]).argmax())),
            "report": report,
            "confusion_matrix": confusion_matrix(y[test], predictions, labels=labels).tolist(),
            "losses": losses,
        })
        if args.save_model and seed == args.seeds[0]:
            torch.save(model.state_dict(), args.save_model)

    summary = {"split": args.split, "epochs": args.epochs, "n_cycles": len(y)}
    present = [c for k, c in enumerate(CLASSES) if (y == k).any()]
    series = {"accuracy": [r["accuracy"] for r in results],
              "majority_baseline": [r["majority_baseline"] for r in results],
              "macro_f1": [np.mean([r["report"][c]["f1-score"] for c in present]) for r in results]}
    for c in present:
        for metric in ("precision", "recall", "f1-score"):
            series[f"{c}/{metric}"] = [r["report"][c][metric] for r in results]
    summary["mean"] = {k: float(np.mean(v)) for k, v in series.items()}
    summary["std"] = {k: float(np.std(v)) for k, v in series.items()}
    for k in series:
        print(f"{k:<22} {summary['mean'][k]:.3f} ± {summary['std'][k]:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": results}, f, indent=2)
