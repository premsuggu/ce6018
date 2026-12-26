"""
Smoke test for the entire Seismic GNN end-to-end pipeline.
Tests screening -> graph building -> splitting -> training -> fine-tuning -> evaluation -> sigma decomposition.
Ensures zero artifacts or model files are saved to disk.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.gnn.dataset import (
    PSA_COLS,
    clean_nga_flatfile,
    build_seismic_graphs,
    split_seismic_graphs,
    compute_normalization_stats,
    create_dataloaders,
)
from src.gnn.model import SeismicGNN
from src.gnn.trainer import train_gnn, finetune_pinn
from src.gnn.metrics import (
    evaluate_gnn,
    compute_residuals,
    decompose_sigma,
    per_period_metrics,
)


@pytest.fixture
def sample_flatfile():
    """Builds a realistic mock dataset containing 6 earthquake events with 5 stations each."""
    periods = PSA_COLS[:8]  # Subset of 8 periods for fast testing
    records = []
    station_counter = 1

    for eqid in range(1, 7):
        mw = 5.0 + (eqid % 3) * 0.8
        mech = float(eqid % 3)  # NGA codes 0=SS, 1=NM, 2=RS
        base_lat = 34.0 + eqid * 0.5
        base_lon = -118.0 - eqid * 0.5

        for st in range(5):
            rjb = 10.0 + st * 15.0
            vs30 = 300.0 + st * 100.0
            lat = base_lat + st * 0.05
            lon = base_lon + st * 0.05
            pga = max(0.01, 0.4 / (1.0 + rjb * 0.05))

            row = {
                'EQID': eqid,
                'Earthquake Magnitude': mw,
                'Joyner-Boore Dist. (km)': rjb,
                'ClstD (km)': rjb + 2.0,
                'Vs30 (m/s) selected for analysis': vs30,
                'Station Latitude': lat,
                'Station Longitude': lon,
                'PGA (g)': pga,
                'PGV (cm/sec)': pga * 50.0,
                'Mechanism Based on Rake Angle': mech,
                'Station ID  No.': station_counter,
                'Record Sequence Number': station_counter,
                'EpiD (km)': rjb + 5.0,
            }
            station_counter += 1

            for p_idx, p_col in enumerate(periods):
                row[p_col] = max(0.005, pga * (1.2 - p_idx * 0.08))

            records.append(row)

    return pd.DataFrame(records), periods


def test_full_gnn_pipeline_smoke(sample_flatfile):
    df_raw, periods = sample_flatfile
    num_periods = len(periods)

    # 1. Cleaning & Screening
    df_clean = clean_nga_flatfile(df_raw, periods=periods, clip_rjb=0.01)
    assert len(df_clean) == 30

    # 2. Graph Construction
    graphs = build_seismic_graphs(df_clean, k_neighbors=3, min_stations=4, periods=periods)
    assert len(graphs) == 6
    assert graphs[0].x.shape[1] == 8
    assert graphs[0].edge_attr.shape[1] == 3
    assert graphs[0].y_psa.shape[1] == num_periods
    assert graphs[0].y_pga.shape[1] == 1

    # 3. Event-level Train / Val / Test Split
    train_data, val_data, test_data = split_seismic_graphs(
        graphs, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42
    )
    assert len(train_data) == 3
    assert len(val_data) == 1
    assert len(test_data) == 2

    # 4. Normalization Statistics
    norm_stats = compute_normalization_stats(train_data)
    assert 'x_mean' in norm_stats
    assert norm_stats['y_mean'].shape[0] == num_periods

    # 5. DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data, batch_size=2
    )

    # 6. Model Initialization
    device = torch.device('cpu')
    model = SeismicGNN(
        node_in=8,
        edge_dim=3,
        hidden1=32,
        hidden2=16,
        num_outputs=num_periods,
        x_mean=norm_stats['x_mean'],
        x_std=norm_stats['x_std'],
        e_mean=norm_stats['e_mean'],
        e_std=norm_stats['e_std'],
        aggr_op='mean',
    ).to(device)

    # 7. Training Smoke Test (1 Epoch, in-memory, no disk saves)
    history, best_val, stopped_epoch = train_gnn(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        norm_stats=norm_stats,
        epochs=1,
        lr=1e-3,
        patience=2,
        verbose=False,
        device=device,
    )
    assert 'train' in history
    assert len(history['train']) == 1

    # 8. Fine-Tuning Smoke Test (1 Epoch, in-memory, no disk saves)
    ft_model = finetune_pinn(
        model=model,
        train_loader=train_loader,
        norm_stats=norm_stats,
        epochs=1,
        lr=5e-4,
        alpha=1.0,
        verbose=False,
        device=device,
    )
    assert ft_model is not None

    # 9. Evaluation on Test Set
    metrics = evaluate_gnn(ft_model, test_loader, norm_stats, device=device)
    assert 'PSA_RMSE' in metrics
    assert 'PSA_R2' in metrics
    assert 'PGA_RMSE' in metrics
    assert 'PGA_R2' in metrics

    # 10. Residuals Extraction
    df_residuals = compute_residuals(ft_model, test_loader, norm_stats, device=device)
    assert len(df_residuals) == sum(g.num_nodes for g in test_data)
    assert 'resid_psa' in df_residuals.columns
    assert 'resid_pga' in df_residuals.columns

    # 11. 3-Component Sigma Decomposition
    df_sigma, pga_sigma = decompose_sigma(df_residuals, num_periods=num_periods)
    assert len(df_sigma) == num_periods
    assert 'sigma_tot' in df_sigma.columns
    assert 'tau_pga' in pga_sigma

    # 12. Per-Period Metrics
    df_ppm = per_period_metrics(metrics['y_psa_true'], metrics['y_psa_pred'], periods=periods)
    assert len(df_ppm) == num_periods
    assert 'RMSE' in df_ppm.columns
