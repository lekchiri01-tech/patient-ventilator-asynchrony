"""Découpage en cycles respiratoires et étiquetage des asynchronies de cyclage.

Usage :
    python src/preprocessing.py --data data/Waveforms --out data/cycles.npz
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

CLASSES = ["None", "Premature", "Delayed"]
MAX_LEN = 500            # échantillons par cycle (5 s à 100 Hz)
MIN_LEN = 50             # cycles plus courts : ignorés
PMUS_THRESHOLD = -1.0    # cmH2O : en dessous, le patient fait un effort
TOLERANCE = 0.1          # s : décalage accepté entre patient et machine
MIN_PEAK_FLOW = 0.2      # L/s : en dessous, ce n'est pas une insufflation


def rising_edges(positive):
    """Indices où un tableau booléen passe de False à True."""
    previous = np.r_[False, positive[:-1]]
    return np.flatnonzero(positive & ~previous)


def smooth(flow, window=5):
    return pd.Series(flow).rolling(window, center=True).mean().fillna(0).to_numpy()


def find_breaths(flow):
    """Renvoie les triplets (début, fin d'insufflation, fin du cycle).

    Les passages par zéro dus au bruit de la ligne de base sont écartés : seules
    les phases dont le débit atteint MIN_PEAK_FLOW comptent comme insufflations.
    """
    smoothed = smooth(flow)
    positive = smoothed > 0
    starts = rising_edges(positive)
    ends = rising_edges(~positive)
    insufflations = []
    for start in starts:
        after = ends[ends > start]
        if len(after) and smoothed[start:after[0]].max() >= MIN_PEAK_FLOW:
            insufflations.append((start, after[0]))
    return [
        (start, end, following)
        for (start, end), (following, _) in zip(insufflations, insufflations[1:])
        if following - start > MIN_LEN
    ]


def label_breath(time, pmus, start, mech_end):
    """Compare la fin de l'insufflation à la fin de l'effort du patient."""
    effort = pmus < PMUS_THRESHOLD
    during = np.flatnonzero(effort[start:mech_end + 1])
    if not len(during):
        return "None"  # aucun effort pendant l'insufflation
    neural_end = start + during[-1]
    while neural_end + 1 < len(effort) and effort[neural_end + 1]:
        neural_end += 1  # l'effort continue après l'insufflation
    gap = time[mech_end] - time[neural_end]
    if gap < -TOLERANCE:
        return "Premature"
    if gap > TOLERANCE:
        return "Delayed"
    return "None"


def legacy_breaths(time, flow, pmus):
    """Reproduit le script du mémoire, bug compris (voir README).

    Chaque échantillon à débit positif y était pris pour un début de cycle : les
    segments gardés commencent donc à la fin de l'insufflation.
    """
    starts = np.flatnonzero(smooth(flow) > 0)
    for start, end in zip(starts, starts[1:]):
        if end - start <= MIN_LEN:
            continue
        negative = np.flatnonzero(flow[start:end] < 0)
        if not len(negative):
            continue
        t, p = time[start:end], pmus[start:end]
        mech_end = t[negative[0]]
        effort = t[(p < PMUS_THRESHOLD) & (t < mech_end + 1.0)]
        gap = mech_end - effort[-1] if len(effort) else 0.0
        label = "Premature" if gap < -TOLERANCE else "Delayed" if gap > TOLERANCE else "None"
        yield start, end, label


def to_fixed_length(flow, paw, start, end):
    """Tenseur (2, MAX_LEN) : troncature ou complément par des zéros."""
    out = np.zeros((2, MAX_LEN), dtype=np.float32)
    n = min(end - start, MAX_LEN)
    out[0, :n] = flow[start:start + n]
    out[1, :n] = paw[start:start + n]
    return out


def process_run(path, legacy=False):
    df = pd.read_csv(path)
    if "pmus" not in df.columns:
        return None  # sans pression musculaire, pas de vérité terrain
    time, flow, paw, pmus = (df[c].to_numpy() for c in ("time", "flow", "paw", "pmus"))
    if legacy:
        items = list(legacy_breaths(time, flow, pmus))
    else:
        items = [(s, e, label_breath(time, pmus, s, m)) for s, m, e in find_breaths(flow)]
    if not items:
        return None
    x = np.stack([to_fixed_length(flow, paw, s, e) for s, e, _ in items])
    y = np.array([CLASSES.index(label) for *_, label in items])
    return x, y


def build_dataset(folder, legacy=False, workers=4):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise SystemExit(f"Aucun fichier CSV dans {folder}")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(partial(process_run, legacy=legacy), files, chunksize=20))
    kept = [(i, r) for i, r in enumerate(results) if r is not None]
    x = np.concatenate([r[0] for _, r in kept])
    y = np.concatenate([r[1] for _, r in kept])
    run = np.concatenate([np.full(len(r[1]), i) for i, r in kept])
    print(f"{len(files)} simulations, {len(kept)} utilisées, {len(y)} cycles")
    for k, name in enumerate(CLASSES):
        print(f"  {name:<10} {np.sum(y == k):>6}  ({np.mean(y == k):.1%})")
    return x, y, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Waveforms")
    parser.add_argument("--out", default="data/cycles.npz")
    parser.add_argument("--legacy", action="store_true", help="découpage du mémoire")
    args = parser.parse_args()
    x, y, run = build_dataset(args.data, args.legacy)
    np.savez(args.out, x=x, y=y, run=run)
