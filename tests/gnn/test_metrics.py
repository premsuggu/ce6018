"""
Unit tests for GNN evaluation metrics and 3-component sigma decomposition.
"""

import numpy as np
import pandas as pd
import pytest

from src.gnn.metrics import decompose_sigma, per_period_metrics


def test_per_period_metrics():
    y_true = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
    ])
    y_pred = np.array([
        [1.1, 1.9],
        [1.9, 3.1],
        [3.1, 3.9],
    ])
    df_metrics = per_period_metrics(y_true, y_pred, periods=['T0.010S', 'T0.020S'])
    assert len(df_metrics) == 2
    assert 'RMSE' in df_metrics.columns
    assert 'R2' in df_metrics.columns
    assert 'Bias' in df_metrics.columns
    assert (df_metrics['RMSE'] >= 0.0).all()


def test_decompose_sigma():
    # 2 events, 3 stations each, 2 periods
    records = []
    # Event 1: true - pred has mean +0.5
    for st in range(3):
        records.append({
            'EQID': 1,
            'Station_ID': st,
            'resid_pga': 0.5 + (st - 1) * 0.1,
            'resid_psa': np.array([0.5 + (st - 1) * 0.1, 0.4 + (st - 1) * 0.1]),
        })
    # Event 2: true - pred has mean -0.5
    for st in range(3):
        records.append({
            'EQID': 2,
            'Station_ID': 10 + st,
            'resid_pga': -0.5 + (st - 1) * 0.1,
            'resid_psa': np.array([-0.5 + (st - 1) * 0.1, -0.4 + (st - 1) * 0.1]),
        })

    df_residuals = pd.DataFrame(records)
    df_sigma, pga_sigma = decompose_sigma(df_residuals, num_periods=2)

    assert 'tau' in df_sigma.columns
    assert 'phi' in df_sigma.columns
    assert 'sigma_tot' in df_sigma.columns

    # Verify mathematical identity: sigma_tot = sqrt(tau^2 + phi^2)
    expected_sigma_tot = np.sqrt(df_sigma['tau'] ** 2 + df_sigma['phi'] ** 2)
    assert np.allclose(df_sigma['sigma_tot'], expected_sigma_tot)

    expected_pga_sigma = np.sqrt(pga_sigma['tau_pga'] ** 2 + pga_sigma['phi_pga'] ** 2)
    assert np.isclose(pga_sigma['sigma_tot_pga'], expected_pga_sigma)
