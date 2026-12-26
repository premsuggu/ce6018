"""Tests for shared cleaning (India_ResP) and event-level splits."""

import numpy as np
import pandas as pd
import pytest

from src.common import PSA_COLS, clean_india, fold_partition, make_event_folds, make_event_split


def mock_india(n_events=6, per_event=4):
    rows = []
    for ev in range(n_events):
        for st in range(per_event):
            row = {'slNo': ev * 10 + st, 'EvID': ev, 'Stcode': f'S{st}', 'M': 5.0, 'RJB': 10.0 + st,
                   'Repi': 12.0 + st, 'Vs30Sc': ['A', 'B', 'C', 'nan'][st], 'FM_Type': 'Thrust', 'PGA': 0.05}
            for p in PSA_COLS[:3]:
                row[f'D_T{float(p[1:-1]):g}'] = 0.05
            rows.append(row)
    return pd.DataFrame(rows)


def test_clean_india_drops_unknown_site_class_and_maps_mechanism():
    df = clean_india(mock_india(), periods=PSA_COLS[:3])
    assert len(df) == 6 * 3                         # 'nan' site class rows removed
    assert set(df['Vs30']) == {1500.0, 1067.7, 523.1}
    assert (df['fault_RS'] == 1.0).all() and (df['fault_SS'] == 0.0).all()
    assert list(df.columns[-3:]) == PSA_COLS[:3]


def test_event_split_is_disjoint_and_complete():
    eq = np.repeat(np.arange(100), 3)
    s = make_event_split(eq, seed=1)
    tr, va, te = set(s['train']), set(s['val']), set(s['test'])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(100))
    assert make_event_split(eq, seed=1) == s        # deterministic


def test_folds_cover_events_once_and_are_balanced():
    rng = np.random.default_rng(0)
    eq = np.repeat(np.arange(60), rng.integers(1, 15, 60))
    folds = make_event_folds(eq, n_folds=5)
    flat = [e for f in folds for e in f]
    assert sorted(flat) == list(range(60))
    counts = [np.isin(eq, f).sum() for f in folds]
    assert max(counts) - min(counts) <= 15
    part = fold_partition(folds, 2)
    assert set(part['test']) == set(folds[2])
    assert not set(part['train']) & set(part['val'])
    assert not (set(part['train']) | set(part['val'])) & set(part['test'])
