"""
Unit tests for TabNet loss functions and physics-informed regularizers.
"""

import numpy as np
import pytest
import torch

from src.tabnet.loss import LogDomainMSELoss, TabNetPhysicsLoss
from src.tabnet.model import build_tabnet_regressor


def test_log_domain_mse_loss():
    loss_fn = LogDomainMSELoss()
    y_pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y_true = torch.tensor([[1.0, 1.0], [3.0, 3.0]])

    loss = loss_fn(y_pred, y_true)
    assert loss.item() == 0.5
    loss.backward()
    assert y_pred.grad is not None


def test_tabnet_physics_loss_forward():
    input_dim = 8
    output_dim = 11

    x_mean = np.zeros(input_dim, dtype=np.float32)
    x_std = np.ones(input_dim, dtype=np.float32)
    y_mean = np.zeros(output_dim, dtype=np.float32)
    y_std = np.ones(output_dim, dtype=np.float32)

    physics_loss = TabNetPhysicsLoss(
        scaler_X_mean=x_mean,
        scaler_X_std=x_std,
        scaler_y_mean=y_mean,
        scaler_y_std=y_std,
    )

    model = build_tabnet_regressor(
        cfg={'n_d': 16, 'n_a': 16, 'n_steps': 2},
        input_dim=input_dim,
        output_dim=output_dim,
        device='cpu',
    )

    total_loss, loss_dict = physics_loss(model.network)

    assert isinstance(total_loss, torch.Tensor)
    assert total_loss.ndim == 0
    assert total_loss.item() >= 0.0

    # Verify that every GMM physics rule is reported (shared with the GNN)
    from src.common.physics import RULES
    for key in [r for r in RULES if r != 'P7_short_period_limit'] + ['total_phys']:
        assert key in loss_dict
        assert loss_dict[key] >= 0.0

    # Verify backward pass / gradient flow through model.network
    total_loss.backward()
    trainable_params = [p for p in model.network.parameters() if p.requires_grad]
    has_grad = any(p.grad is not None for p in trainable_params)
    assert has_grad


def test_spectral_smoothness_loss():
    from src.tabnet.loss import SpectralSmoothnessLoss
    smooth_fn = SpectralSmoothnessLoss()
    # Perfectly linear spectra -> 2nd diff should be 0.0
    y_linear = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    loss = smooth_fn(y_linear, is_scaled=False)
    assert abs(loss.item()) < 1e-6

    # Jagged spectra -> 2nd diff > 0.0
    y_jagged = torch.tensor([[0.0, 1.0, 3.0, 1.0, 4.0]], requires_grad=True)
    loss_jagged = smooth_fn(y_jagged, is_scaled=False)
    assert loss_jagged.item() > 0.0
    loss_jagged.backward()
    assert y_jagged.grad is not None

