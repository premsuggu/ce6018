"""
Unit tests for DualMSELoss and PhysicsPINNLoss.
"""

import pytest
import torch

from src.gnn.loss import DualMSELoss


def test_dual_mse_loss():
    criterion = DualMSELoss(alpha_psa=1.0, alpha_pga=2.0)

    psa_pred = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    psa_true = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    pga_pred = torch.tensor([[0.5]], dtype=torch.float32)
    pga_true = torch.tensor([[0.5]], dtype=torch.float32)

    total_loss, loss_psa, loss_pga = criterion(psa_pred, psa_true, pga_pred, pga_true)
    assert total_loss.item() == 0.0
    assert loss_psa.item() == 0.0
    assert loss_pga.item() == 0.0

    # Test non-zero error
    psa_pred_err = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
    total_loss, loss_psa, loss_pga = criterion(psa_pred_err, psa_true, pga_pred, pga_true)
    # loss_psa = mean((1^2 + 1^2)) = 1.0, loss_pga = 0.0 -> total = 1.0
    assert pytest.approx(loss_psa.item()) == 1.0
    assert pytest.approx(total_loss.item()) == 1.0


def test_physics_pinn_loss_mock():
    pyg = pytest.importorskip("torch_geometric")
    from src.gnn.loss import PhysicsPINNLoss
    from src.gnn.model import SeismicGNN

    y_mean = torch.zeros(5)
    y_std = torch.ones(5)
    e_mean = torch.zeros(3)

    pinn_loss = PhysicsPINNLoss(y_mean, y_std, e_mean, n_syn=4)
    model = SeismicGNN(node_in=8, edge_dim=3, hidden1=16, hidden2=8, num_outputs=5)

    loss_val = pinn_loss(model)
    assert isinstance(loss_val, torch.Tensor)
    assert loss_val.ndim == 0
    assert loss_val.item() >= 0.0
