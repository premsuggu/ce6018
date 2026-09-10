"""
Unit tests for the modular plotting functions in src/plotting/.
"""

import matplotlib
matplotlib.use('Agg')  # Headless backend for testing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from src.gnn.model import SeismicGNN
from src.plotting import (
    plot_attenuation_pga,
    plot_attenuation_psa,
    plot_earthquake_map,
    plot_per_period_performance,
    plot_regression_scatter,
    plot_residuals_distribution,
    plot_residuals_per_feature,
    plot_sigma_decomposition,
    plot_sensitivity_spectra,
)


@pytest.fixture
def mock_plot_data():
    periods = ['T0.010S', 'T0.100S', 'T0.500S', 'T1.000S']
    df_data = pd.DataFrame({
        'Mw': [5.5, 6.2, 7.1, 4.8],
        'Rjb': [10.0, 25.0, 50.0, 80.0],
        'Vs30': [400.0, 600.0, 760.0, 300.0],
        'PGA (g)': [0.25, 0.15, 0.10, 0.05],
        'fault_SS': [1.0, 0.0, 0.0, 1.0],
        'fault_RS': [0.0, 0.0, 1.0, 0.0],
        'fault_NM': [0.0, 1.0, 0.0, 0.0],
        'Station_Lat': [34.0, 34.5, 35.0, 35.5],
        'Station_Lon': [-118.0, -118.5, -119.0, -119.5],
        'T0.010S': [0.25, 0.15, 0.10, 0.05],
        'T0.100S': [0.35, 0.20, 0.12, 0.06],
        'T0.500S': [0.20, 0.12, 0.08, 0.03],
        'T1.000S': [0.15, 0.08, 0.05, 0.02],
    })
    norm_stats = {
        'x_mean': torch.zeros(8),
        'x_std': torch.ones(8),
        'e_mean': torch.zeros(3),
        'e_std': torch.ones(3),
        'y_mean': torch.zeros(4),
        'y_std': torch.ones(4),
        'y_pga_mean': torch.zeros(1),
        'y_pga_std': torch.ones(1),
    }
    model = SeismicGNN(node_in=8, edge_dim=3, hidden1=16, hidden2=8, num_outputs=4)
    return df_data, norm_stats, model, periods


def test_plot_regression_scatter():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])
    fig = plot_regression_scatter(y_true, y_pred)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_residuals(mock_plot_data):
    df_data, _, _, _ = mock_plot_data
    df_residuals = pd.DataFrame({
        'Mw': np.random.uniform(5.0, 7.5, 30),
        'Rjb': np.random.uniform(5.0, 150.0, 30),
        'Vs30': np.random.uniform(200.0, 1000.0, 30),
        'resid_pga': np.random.normal(0, 0.3, 30),
    })
    fig1 = plot_residuals_per_feature(df_residuals)
    assert isinstance(fig1, plt.Figure)
    plt.close(fig1)

    fig2 = plot_residuals_distribution(df_residuals['resid_pga'].values)
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)


def test_plot_sigma():
    df_sigma = pd.DataFrame({
        'tau': [0.2, 0.22, 0.25],
        'phi': [0.4, 0.42, 0.45],
        'sigma_tot': [0.45, 0.47, 0.51],
    })
    fig = plot_sigma_decomposition(df_sigma, ['T0.010S', 'T0.100S', 'T1.000S'])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_resolve_fault_mechanism(mock_plot_data):
    from src.plotting.attenuation import _resolve_fault_mechanism
    df_data, _, _, _ = mock_plot_data
    
    # Test representative mechanism calculation
    ss, rs, nm = _resolve_fault_mechanism('representative', df_data, mw_lo=5.0, mw_hi=6.0)
    assert np.isclose(ss + rs + nm, 1.0)
    assert ss == 1.0  # Only Mw=5.5 is in (5, 6] with SS=1.0

    # Test explicit mechanisms
    assert _resolve_fault_mechanism('SS', df_data) == (1.0, 0.0, 0.0)
    assert _resolve_fault_mechanism('RS', df_data) == (0.0, 1.0, 0.0)
    assert _resolve_fault_mechanism('NM', df_data) == (0.0, 0.0, 1.0)

    # Test invalid mechanism
    with pytest.raises(ValueError):
        _resolve_fault_mechanism('invalid_type', df_data)


def test_plot_attenuation(mock_plot_data):
    df_data, norm_stats, model, periods = mock_plot_data
    # Test default representative mechanism
    fig_psa = plot_attenuation_psa(model, df_data, norm_stats, periods, target_periods=[0.1, 1.0], n_points=10)
    assert isinstance(fig_psa, plt.Figure)
    plt.close(fig_psa)

    fig_pga = plot_attenuation_pga(model, df_data, norm_stats, n_points=10)
    assert isinstance(fig_pga, plt.Figure)
    plt.close(fig_pga)

    # Test explicit mechanism parameter
    fig_pga_ss = plot_attenuation_pga(model, df_data, norm_stats, fault_type='SS', n_points=10)
    assert isinstance(fig_pga_ss, plt.Figure)
    plt.close(fig_pga_ss)


def test_plot_map(mock_plot_data):
    df_data, _, _, _ = mock_plot_data
    fig = plot_earthquake_map(df_data)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_period_parsing():
    from src.plotting.spectra import _parse_period_seconds
    from src.plotting.performance import plot_per_period_performance
    
    # Test across multiple flatfile naming conventions
    cols = ['T0.010S', 'sa_0.200', '0.500', 'T1.000S']
    parsed = _parse_period_seconds(cols)
    np.testing.assert_allclose(parsed, [0.010, 0.200, 0.500, 1.000])

    df_metrics = pd.DataFrame({
        'period': ['sa_0.010', 'sa_0.100', 'sa_1.000'],
        'R2': [0.8, 0.85, 0.75],
        'RMSE': [0.3, 0.28, 0.35],
        'Bias': [0.01, -0.02, 0.03],
    })
    fig = plot_per_period_performance(df_metrics)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_sigma_variance_consistency():
    from src.plotting.tables import compute_residuals_and_sigma
    
    # Generate test residuals
    np.random.seed(42)
    y_true = np.random.normal(0, 1, (50, 3))
    y_pred = np.random.normal(0, 0.8, (50, 3))
    output_cols = ['PGA', 'sa_0.200', 'sa_1.000']
    
    df_sig = compute_residuals_and_sigma(y_true, y_pred, output_cols)
    assert len(df_sig) == 3
    
    for _, row in df_sig.iterrows():
        tau = row['Between-Event (tau)']
        phi = row['Within-Event (phi)']
        sig = row['Total Sigma']
        # tau^2 + phi^2 must equal sig^2
        np.testing.assert_allclose(tau**2 + phi**2, sig**2, rtol=1e-5)


def test_regression_scatter_nan_resilience():
    y_true = np.array([1.0, np.nan, 2.5, 3.0, np.inf])
    y_pred = np.array([1.1, 2.0, np.nan, 3.1, 4.0])
    fig = plot_regression_scatter(y_true, y_pred)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_map_graceful_fallback():
    df_no_coords = pd.DataFrame({
        'Mw': [5.5, 6.0],
        'PGA': [0.1, 0.2],
    })
    fig = plot_earthquake_map(df_no_coords)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

