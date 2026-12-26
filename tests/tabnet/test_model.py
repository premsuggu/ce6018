"""
Unit tests for TabNet model building, prediction, and bundle save/load roundtrips.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.tabnet.model import (
    build_tabnet_regressor,
    load_tabnet_bundle,
    predict_tabnet,
    save_tabnet_bundle,
)


def test_build_tabnet_regressor():
    cfg = {'n_d': 16, 'n_a': 16, 'n_steps': 2}
    model = build_tabnet_regressor(cfg=cfg, input_dim=8, output_dim=11, device='cpu')

    assert model.input_dim == 8
    assert model.output_dim == 11
    assert hasattr(model, 'network')
    assert isinstance(model.network, torch.nn.Module)

    # Test forward pass through model.network
    x_test = torch.randn(4, 8)
    out = model.network(x_test)
    out_tensor = out[0] if isinstance(out, tuple) else out
    assert out_tensor.shape == (4, 11)


def test_predict_tabnet():
    cfg = {'n_d': 16, 'n_a': 16, 'n_steps': 2}
    model = build_tabnet_regressor(cfg=cfg, input_dim=8, output_dim=11, device='cpu')

    # Prepare dummy scalers
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_dummy = np.random.uniform(1.0, 10.0, size=(10, 8)).astype(np.float32)
    y_dummy = np.random.uniform(-3.0, 0.0, size=(10, 11)).astype(np.float32)

    scaler_X.fit(X_dummy)
    scaler_y.fit(y_dummy)

    y_log10, y_linear = predict_tabnet(
        model, X_dummy, scaler_X, scaler_y, batch_size=4, device='cpu'
    )

    assert y_log10.shape == (10, 11)
    assert y_linear.shape == (10, 11)
    # Linear ground motion in g must be strictly positive
    assert (y_linear > 0).all()


def test_save_load_tabnet_bundle():
    tmp_dir = tempfile.mkdtemp()
    try:
        cfg = {'n_d': 16, 'n_a': 16, 'n_steps': 2}
        model = build_tabnet_regressor(cfg=cfg, input_dim=8, output_dim=11, device='cpu')

        norm_stats = {
            'x_mean': np.zeros(8, dtype=np.float32),
            'x_std': np.ones(8, dtype=np.float32),
            'y_mean': np.zeros(11, dtype=np.float32),
            'y_std': np.ones(11, dtype=np.float32),
            'feature_cols': ['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7', 'f8'],
        }

        zip_path = save_tabnet_bundle(
            model, norm_stats, save_dir=tmp_dir, model_name="test_model"
        )
        assert Path(zip_path).exists()

        loaded_model, loaded_meta = load_tabnet_bundle(zip_path, device='cpu')
        assert loaded_model.input_dim == 8
        assert loaded_model.output_dim == 11
        assert np.allclose(loaded_meta['x_mean'], norm_stats['x_mean'])
        assert np.allclose(loaded_meta['x_std'], norm_stats['x_std'])
    finally:
        shutil.rmtree(tmp_dir)
