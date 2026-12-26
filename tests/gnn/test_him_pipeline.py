"""
Unit and integration tests for Himalayan/Indian GNN dataset preparation and transfer learning.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.gnn.dataset import (
    PSA_COLS,
    clean_india_resp,
    build_india_graphs,
    split_seismic_graphs,
    compute_normalization_stats,
)
from src.gnn.model import SeismicGNN


@pytest.fixture
def mock_india_resp():
    """Generates a mock regional dataset with 3 events, each having 4 stations."""
    data = []
    periods_subset = PSA_COLS[:10]  # First 10 periods

    for evid in [1, 2, 3]:
        mw = 5.0 + evid * 0.5
        fm = 'Thrust' if evid == 1 else ('Strike-slip' if evid == 2 else 'Normal (down-dip extension)')
        for st in range(4):
            rjb = 10.0 + st * 15.0
            repi = rjb + 5.0
            vs_sc = ['A', 'B', 'C', 'A'][st]
            pga = 0.05 / (1.0 + rjb * 0.05)
            row = {
                'slNo': evid * 10 + st,
                'EvID': evid,
                'Stcode': f'ST{evid}{st}',
                'M': mw,
                'RJB': rjb,
                'Repi': repi,
                'Vs30Sc': vs_sc,
                'Evdepth_km_': 15.0,
                'fR_l': 1,
                'FM_Type': fm,
                'PGA': pga,
                'PGV': pga * 40.0,
            }
            for p in periods_subset:
                # Store with raw D_T... naming
                val = float(p.replace('T', '').replace('S', ''))
                row[f'D_T{val:g}'] = pga * 1.5
            data.append(row)

    return pd.DataFrame(data), periods_subset


def test_clean_india_resp(mock_india_resp):
    df_raw, periods_subset = mock_india_resp
    df_clean = clean_india_resp(df_raw, periods=periods_subset)

    assert len(df_clean) == 12
    assert 'Mw' in df_clean.columns
    assert 'Rjb' in df_clean.columns
    assert 'Vs30' in df_clean.columns
    assert 'log_Rjb' in df_clean.columns
    assert 'log_Vs30' in df_clean.columns
    assert 'fault_SS' in df_clean.columns
    assert 'fault_RS' in df_clean.columns
    assert 'fault_NM' in df_clean.columns

    # Event 1 was Thrust -> fault_RS=1, others 0
    ev1 = df_clean[df_clean['EvID'] == 1]
    assert (ev1['fault_RS'] == 1.0).all()
    assert (ev1['fault_SS'] == 0.0).all()
    assert (ev1['fault_NM'] == 0.0).all()


def test_build_india_graphs(mock_india_resp):
    df_raw, periods_subset = mock_india_resp
    df_clean = clean_india_resp(df_raw, periods=periods_subset)
    graphs = build_india_graphs(df_clean, periods=periods_subset, k=2, min_stations_per_event=4)

    assert len(graphs) == 3
    for g in graphs:
        assert g.x.shape == (4, 8)
        assert g.edge_attr.shape[1] == 3
        assert g.y_psa.shape == (4, len(periods_subset))
        assert g.y_pga.shape == (4, 1)


def test_him_transfer_forward(mock_india_resp):
    df_raw, periods_subset = mock_india_resp
    df_clean = clean_india_resp(df_raw, periods=periods_subset)
    graphs = build_india_graphs(df_clean, periods=periods_subset, k=2, min_stations_per_event=4)

    num_outputs = len(periods_subset)
    model = SeismicGNN(node_in=8, edge_dim=3, hidden1=32, hidden2=16, num_outputs=num_outputs)

    g = graphs[0]
    psa_pred, pga_pred = model(g.x, g.edge_index, g.edge_attr)

    assert psa_pred.shape == (4, num_outputs)
    assert pga_pred.shape == (4, 1)


def test_normalization_stats_constant_feature_uses_unit_std(mock_india_resp):
    """A flag that never varies in training (e.g. fault_NM) must not be divided by ~0."""
    df, periods = mock_india_resp
    clean = clean_india_resp(df, periods=periods)
    clean = clean[clean['fault_NM'] == 0]                 # no normal faults in "training"
    graphs = build_india_graphs(clean, periods=periods)
    stats = compute_normalization_stats(graphs)
    nm = 7                                               # fault_NM column in the node features
    assert stats['x_std'][nm].item() == 1.0
    assert torch.isfinite(stats['x_std']).all() and (stats['x_std'] > 0).all()
