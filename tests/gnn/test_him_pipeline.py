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


def test_him_saved_model_physics():
    """Verifies that the trained Himalayan GNN model checkpoint satisfies all physical constraints."""
    import os
    from src.gnn.model import load_seismic_gnn
    from src.plotting.attenuation import _predict_synthetic_grid

    ckpt_path = 'results/models/gnn/seismic_gnn_him.pt'
    if not os.path.exists(ckpt_path):
        pytest.skip("seismic_gnn_him.pt not present, skipping checkpoint physics test.")

    model, stats, _ = load_seismic_gnn(ckpt_path, device='cpu')

    # 1. Attenuation Monotonicity & Magnitude Ordering
    r_sweep = np.logspace(np.log10(5.0), np.log10(300.0), 20)
    for vs in [270.0, 760.0]:
        all_pga = []
        for mw in [5.5, 6.5, 7.5]:
            x = np.column_stack([
                r_sweep, np.log(r_sweep),
                np.full_like(r_sweep, vs), np.log(np.full_like(r_sweep, vs)),
                np.full_like(r_sweep, mw),
                np.zeros_like(r_sweep), np.ones_like(r_sweep), np.zeros_like(r_sweep)
            ])
            psa, pga = _predict_synthetic_grid(model, x, stats, device='cpu')
            all_pga.append(pga)
            # Distance decay
            assert np.all(np.diff(pga) <= 1e-5), f"PGA not monotonic for Vs30={vs}, Mw={mw}"
        # Magnitude ordering (Mw 5.5 < 6.5 < 7.5)
        assert (all_pga[0] < all_pga[1]).all()
        assert (all_pga[1] < all_pga[2]).all()

    # 2. Site Class Amplification Monotonicity (150 > 360 > 760 > 1100 m/s)
    vs_list = [150.0, 360.0, 760.0, 1100.0]
    x_s = np.column_stack([
        np.full(4, 20.0), np.full(4, np.log(20.0)),
        vs_list, np.log(vs_list),
        np.full(4, 6.5),
        np.zeros(4), np.ones(4), np.zeros(4)
    ])
    psa_s, pga_s = _predict_synthetic_grid(model, x_s, stats, device='cpu')
    assert np.all(np.diff(pga_s) <= 0), "PGA site amplification inversion!"
    assert np.all(np.diff(psa_s[:, 10]) <= 0), "PSA(0.1s) site amplification inversion!"

    # 3. Fault Mechanism Ordering (RS >= SS >= NM)
    mechs = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # RS, SS, NM
    x_f = np.column_stack([
        np.full(3, 20.0), np.full(3, np.log(20.0)),
        np.full(3, 760.0), np.full(3, np.log(760.0)),
        np.full(3, 6.5),
        [m_[0] for m_ in mechs], [m_[1] for m_ in mechs], [m_[2] for m_ in mechs]
    ])
    psa_f, pga_f = _predict_synthetic_grid(model, x_f, stats, device='cpu')
    assert pga_f[0] >= pga_f[1] >= pga_f[2], "PGA fault ordering violated!"
    assert psa_f[0, 10] >= psa_f[1, 10] >= psa_f[2, 10], "PSA at 0.1s fault ordering violated!"
    assert np.all(psa_f[0] >= psa_f[1]), "PSA RS >= SS violated!"
    assert np.all(psa_f[1] >= psa_f[2]), "PSA SS >= NM violated!"

