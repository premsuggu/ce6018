"""
Unit tests for TabNet custom physics-informed training engine and seismological metrics.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.tabnet.dataset import FEATURE_COLS, PSA_COLS, TabNetDataBundle
from src.tabnet.loss import TabNetPhysicsLoss
from src.tabnet.metrics import (
    compute_tabnet_residuals,
    evaluate_tabnet_predictions,
    per_period_tabnet_metrics,
)
from src.tabnet.model import build_tabnet_regressor
from src.tabnet.trainer import EarlyStopping, train_tabnet_with_physics


@pytest.fixture
def tiny_bundle():
    """Builds a tiny TabNetDataBundle for fast unit tests."""
    np.random.seed(42)
    periods = PSA_COLS[:5]
    target_cols = ['log10_PGA'] + [f'log10_{p}' for p in periods]

    X_train = np.random.uniform(1.0, 50.0, size=(20, 8)).astype(np.float32)
    X_val = np.random.uniform(1.0, 50.0, size=(10, 8)).astype(np.float32)
    X_test = np.random.uniform(1.0, 50.0, size=(10, 8)).astype(np.float32)

    y_train = np.random.uniform(-3.0, 0.0, size=(20, 6)).astype(np.float32)
    y_val = np.random.uniform(-3.0, 0.0, size=(10, 6)).astype(np.float32)
    y_test = np.random.uniform(-3.0, 0.0, size=(10, 6)).astype(np.float32)

    df_train = pd.DataFrame(X_train, columns=FEATURE_COLS)
    df_val = pd.DataFrame(X_val, columns=FEATURE_COLS)
    df_test = pd.DataFrame(X_test, columns=FEATURE_COLS)

    return TabNetDataBundle(
        X_train_raw=X_train,
        X_val_raw=X_val,
        X_test_raw=X_test,
        y_train_raw=y_train,
        y_val_raw=y_val,
        y_test_raw=y_test,
        feature_cols=FEATURE_COLS,
        target_cols=target_cols,
        periods=periods,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
    )


def test_train_tabnet_with_physics(tiny_bundle):
    model = build_tabnet_regressor(
        cfg={'n_d': 8, 'n_a': 8, 'n_steps': 2},
        input_dim=tiny_bundle.input_dim,
        output_dim=tiny_bundle.output_dim,
        device='cpu',
    )

    stats = tiny_bundle.get_scaler_stats()
    physics_loss = TabNetPhysicsLoss(
        scaler_X_mean=stats['x_mean'],
        scaler_X_std=stats['x_std'],
        scaler_y_mean=stats['y_mean'],
        scaler_y_std=stats['y_std'],
    )

    trained_model, history = train_tabnet_with_physics(
        model=model,
        bundle=tiny_bundle,
        physics_loss_fn=physics_loss,
        lambda_phys=0.1,
        epochs=3,
        batch_size=8,
        lr=1e-2,
        device='cpu',
        verbose=False,
    )

    assert len(history) == 3
    assert 'train_total_loss' in history.columns
    assert 'val_total_loss' in history.columns
    assert not history['train_total_loss'].isna().any()


def test_train_tabnet_staged(tiny_bundle):
    from src.tabnet.trainer import train_tabnet_staged
    model = build_tabnet_regressor(
        cfg={'n_d': 8, 'n_a': 8, 'n_steps': 2},
        input_dim=tiny_bundle.input_dim,
        output_dim=tiny_bundle.output_dim,
        device='cpu',
    )
    stats = tiny_bundle.get_scaler_stats()
    physics_loss = TabNetPhysicsLoss(
        scaler_X_mean=stats['x_mean'],
        scaler_X_std=stats['x_std'],
        scaler_y_mean=stats['y_mean'],
        scaler_y_std=stats['y_std'],
    )
    trained_model, history = train_tabnet_staged(
        model=model,
        bundle=tiny_bundle,
        physics_loss_fn=physics_loss,
        stage1_epochs=2,
        stage2_epochs=2,
        batch_size=8,
        stage1_lr=1e-2,
        stage2_lr=1e-3,
        lambda_smooth=0.01,
        lambda_phys=0.1,
        device='cpu',
        verbose=False,
    )
    assert len(history) == 4
    assert 'stage' in history.columns
    assert set(history['stage'].unique()) == {1, 2}
    assert 'train_total_loss' in history.columns


def test_metrics_and_residuals(tiny_bundle):
    y_true = tiny_bundle.y_test_raw
    y_pred = y_true + np.random.normal(0.0, 0.05, size=y_true.shape)

    metrics = evaluate_tabnet_predictions(
        y_true_log=y_true,
        y_pred_log=y_pred,
        periods=tiny_bundle.periods,
        has_pga=True,
        label="Unit Test",
    )

    assert 'total_r2' in metrics
    assert 'psa_r2' in metrics
    assert 'pga_r2' in metrics
    assert metrics['total_r2'] > 0.5

    df_res = compute_tabnet_residuals(
        df_eval=tiny_bundle.df_test,
        y_true_log=y_true,
        y_pred_log=y_pred,
        periods=tiny_bundle.periods,
        has_pga=True,
    )
    assert 'res_pga' in df_res.columns
    assert 'res_psa_mean' in df_res.columns

    df_per_period = per_period_tabnet_metrics(
        y_true_log=y_true,
        y_pred_log=y_pred,
        periods=tiny_bundle.periods,
        has_pga=True,
    )
    assert len(df_per_period) == len(tiny_bundle.periods) + 1
    assert 'r2' in df_per_period.columns
