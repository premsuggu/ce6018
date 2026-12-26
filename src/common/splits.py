"""
Event-level data partitioning shared by every model.

All splits are made on earthquake IDs (EQID), never on records, so no event
contributes records to more than one partition (prevents intra-event leakage).
The split is saved to JSON once and re-loaded by every pipeline, so TabNet and the
GNN are trained, validated and tested on exactly the same events.
"""

import json
import os
from typing import Dict, List, Sequence

import numpy as np


def make_event_split(
    eqids: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Random 70/15/15 partition of the *unique* event IDs."""
    events = np.array(sorted(set(int(e) for e in eqids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(events)
    n_train = int(round(train_ratio * len(events)))
    n_val = int(round(val_ratio * len(events)))
    return {
        'train': sorted(events[:n_train].tolist()),
        'val': sorted(events[n_train:n_train + n_val].tolist()),
        'test': sorted(events[n_train + n_val:].tolist()),
        'seed': seed,
    }


def make_event_folds(
    eqids: Sequence[int],
    n_folds: int = 5,
    seed: int = 42,
) -> List[List[int]]:
    """
    Grouped K-fold over events, balanced by record count.
    Events are shuffled, then assigned largest-first to the fold that currently holds
    the fewest records, so folds have similar numbers of records *and* events.
    """
    eqids = np.asarray([int(e) for e in eqids])
    events, counts = np.unique(eqids, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(events))
    order = order[np.argsort(-counts[order], kind='stable')]
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    load = np.zeros(n_folds)
    n_ev = np.zeros(n_folds)
    for i in order:
        k = int(np.lexsort((n_ev, load))[0])
        folds[k].append(int(events[i]))
        load[k] += counts[i]
        n_ev[k] += 1
    return [sorted(f) for f in folds]


def fold_partition(
    folds: List[List[int]],
    test_fold: int,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Test = one fold; the remaining events are split into train / val (for early stopping)."""
    rest = np.array(sorted(e for k, f in enumerate(folds) if k != test_fold for e in f))
    rng = np.random.default_rng(seed + test_fold)
    rng.shuffle(rest)
    n_val = max(1, int(round(val_fraction * len(rest))))
    return {'train': sorted(rest[n_val:].tolist()), 'val': sorted(rest[:n_val].tolist()),
            'test': sorted(folds[test_fold])}


def save_split(split, path: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(split, f, indent=1)


def load_split(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
