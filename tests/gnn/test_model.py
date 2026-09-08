"""
Unit tests for SeismicGNN architectures.
"""

import pytest
import torch


def test_seismic_gnn_forward():
    pyg = pytest.importorskip("torch_geometric")
    from src.gnn.model import SeismicGNN, SeismicGNN_3Layer

    num_nodes = 6
    num_periods = 10
    x = torch.randn(num_nodes, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5],
                               [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    edge_attr = torch.randn(6, 3)

    # 2-Layer baseline
    model_2l = SeismicGNN(node_in=8, edge_dim=3, hidden1=32, hidden2=16, num_outputs=num_periods)
    psa_pred, pga_pred = model_2l(x, edge_index, edge_attr)

    assert psa_pred.shape == (num_nodes, num_periods)
    assert pga_pred.shape == (num_nodes, 1)

    # 3-Layer variant
    model_3l = SeismicGNN_3Layer(node_in=8, edge_dim=3, hidden1=32, hidden2=16, hidden3=8, num_outputs=num_periods)
    psa_3l, pga_3l = model_3l(x, edge_index, edge_attr)

    assert psa_3l.shape == (num_nodes, num_periods)
    assert pga_3l.shape == (num_nodes, 1)


def test_load_seismic_gnn(tmp_path):
    pyg = pytest.importorskip("torch_geometric")
    from src.gnn.model import SeismicGNN, load_seismic_gnn

    num_periods = 10
    model = SeismicGNN(node_in=8, edge_dim=3, hidden1=32, hidden2=16, num_outputs=num_periods)
    ckpt_path = tmp_path / "test_gnn.pt"

    torch.save({
        "model_state": model.state_dict(),
        "x_mean": torch.zeros(8),
        "x_std": torch.ones(8),
        "e_mean": torch.zeros(3),
        "e_std": torch.ones(3),
        "y_mean": torch.zeros(num_periods),
        "y_std": torch.ones(num_periods),
        "y_pga_mean": torch.tensor(0.0),
        "y_pga_std": torch.tensor(1.0),
        "NUM_PERIODS": num_periods,
        "aggr_op": "mean",
    }, ckpt_path)

    loaded_model, norm_stats, ckpt = load_seismic_gnn(str(ckpt_path), device="cpu", hidden1=32, hidden2=16)
    assert isinstance(loaded_model, SeismicGNN)
    assert loaded_model.act_name == "relu"
    assert "x_mean" in norm_stats
    assert ckpt["NUM_PERIODS"] == num_periods


def test_seismic_gnn_activations():
    pyg = pytest.importorskip("torch_geometric")
    from src.gnn.model import SeismicGNN

    num_nodes = 6
    num_periods = 10
    x = torch.randn(num_nodes, 8, requires_grad=True)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5],
                               [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    edge_attr = torch.randn(6, 3)

    for act_name in ["silu", "gelu", "relu"]:
        model = SeismicGNN(node_in=8, edge_dim=3, hidden1=32, hidden2=16, num_outputs=num_periods, act=act_name)
        assert model.act_name == act_name

        psa_pred, pga_pred = model(x, edge_index, edge_attr)
        assert psa_pred.shape == (num_nodes, num_periods)
        assert pga_pred.shape == (num_nodes, 1)

        # Verify gradient flow is smooth and non-NaN
        loss = psa_pred.sum() + pga_pred.sum()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any()
                assert not torch.isinf(p.grad).any()
