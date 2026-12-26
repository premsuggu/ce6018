"""
Seismic Graph Neural Network (GNN) model architectures.
Exact implementation from others/gnn/GNN.ipynb.
"""

from typing import Any, Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv


def _get_activation(act_name: str) -> nn.Module:
    """
    Returns activation module matching name: 'silu', 'gelu', or 'relu'.
    SiLU (Swish) is the recommended default for smooth, physically consistent attenuation curves.
    """
    name = act_name.lower()
    if name == "silu":
        return nn.SiLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "relu":
        return nn.ReLU()
    else:
        raise ValueError(f"Unsupported activation: '{act_name}'. Supported: 'silu', 'gelu', 'relu'.")


class SeismicGNN(nn.Module):
    """
    Edge-Conditioned Graph Neural Network for seismic PSA and PGA prediction.

    Node features : [Rjb, log_Rjb, Vs30, log_Vs30, Mw, fault_SS, fault_RS, fault_NM]  → 8 dims
    Edge features : [ΔRjb, ΔVs30, D_haversine_km]                                      → 3 dims
    Output        : ln(PSA) for all NUM_PERIODS periods (y_psa) and ln(PGA) (y_pga)
    """

    def __init__(
        self,
        node_in: int = 8,
        edge_dim: int = 3,
        hidden1: int = 64,
        hidden2: int = 32,
        num_outputs: int = 90,
        x_mean: Optional[torch.Tensor] = None,
        x_std: Optional[torch.Tensor] = None,
        e_mean: Optional[torch.Tensor] = None,
        e_std: Optional[torch.Tensor] = None,
        aggr_op: str = 'mean',
        act: str = 'silu',
    ):
        super().__init__()
        self.act_name = act.lower()
        self.act = _get_activation(act)

        # Normalisation buffers (saved and loaded with model state_dict)
        self.register_buffer('x_mean', x_mean if x_mean is not None else torch.zeros(node_in))
        self.register_buffer('x_std', x_std if x_std is not None else torch.ones(node_in))
        self.register_buffer('e_mean', e_mean if e_mean is not None else torch.zeros(edge_dim))
        self.register_buffer('e_std', e_std if e_std is not None else torch.ones(edge_dim))

        # Edge MLPs: map edge features → per-edge weight matrices
        self.edge_nn1 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            _get_activation(act),
            nn.Linear(32, node_in * hidden1),
        )

        self.edge_nn2 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            _get_activation(act),
            nn.Linear(32, hidden1 * hidden2),
        )

        # NNConv message-passing layers
        self.conv1 = NNConv(node_in, hidden1, self.edge_nn1, aggr=aggr_op)
        self.conv2 = NNConv(hidden1, hidden2, self.edge_nn2, aggr=aggr_op)

        # Readout: node embedding -> PSA predictions for ALL periods
        self.readout_psa = nn.Sequential(
            nn.Linear(hidden2 + node_in, 64),
            _get_activation(act),
            nn.Linear(64, num_outputs),
        )

        # Readout: node embedding → PGA prediction
        self.readout_pga = nn.Sequential(
            nn.Linear(hidden2 + node_in, 32),
            _get_activation(act),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns:
            psa_pred: scaled prediction for all periods [N, num_outputs]
            pga_pred: scaled prediction for PGA [N, 1]
        """
        # Standardize inputs
        x_norm = (x - self.x_mean) / self.x_std
        e_norm = (edge_attr - self.e_mean) / self.e_std

        # Message Passing
        out = self.act(self.conv1(x_norm, edge_index, e_norm))
        out = self.act(self.conv2(out, edge_index, e_norm))

        # Skip connection: concatenate original scaled features
        out = torch.cat([out, x_norm], dim=1)

        # Non-linear readout → [N, NUM_PERIODS] and [N, 1]
        psa_pred = self.readout_psa(out)
        pga_pred = self.readout_pga(out)
        return psa_pred, pga_pred


class SeismicGNN_3Layer(nn.Module):
    """
    3-Layer Edge-Conditioned Graph Neural Network variant for depth ablation study.
    Reference: Cell 8 of others/gnn/GNN.ipynb.
    """

    def __init__(
        self,
        node_in: int = 8,
        edge_dim: int = 3,
        hidden1: int = 64,
        hidden2: int = 32,
        hidden3: int = 16,
        num_outputs: int = 90,
        x_mean: Optional[torch.Tensor] = None,
        x_std: Optional[torch.Tensor] = None,
        e_mean: Optional[torch.Tensor] = None,
        e_std: Optional[torch.Tensor] = None,
        aggr_op: str = 'mean',
        act: str = 'silu',
    ):
        super().__init__()
        self.act_name = act.lower()
        self.act = _get_activation(act)

        self.register_buffer('x_mean', x_mean if x_mean is not None else torch.zeros(node_in))
        self.register_buffer('x_std', x_std if x_std is not None else torch.ones(node_in))
        self.register_buffer('e_mean', e_mean if e_mean is not None else torch.zeros(edge_dim))
        self.register_buffer('e_std', e_std if e_std is not None else torch.ones(edge_dim))

        # Layer 1
        self.edge_nn1 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            _get_activation(act),
            nn.Linear(32, node_in * hidden1),
        )
        self.conv1 = NNConv(node_in, hidden1, self.edge_nn1, aggr=aggr_op)

        # Layer 2
        self.edge_nn2 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            _get_activation(act),
            nn.Linear(32, hidden1 * hidden2),
        )
        self.conv2 = NNConv(hidden1, hidden2, self.edge_nn2, aggr=aggr_op)

        # Layer 3
        self.edge_nn3 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            _get_activation(act),
            nn.Linear(32, hidden2 * hidden3),
        )
        self.conv3 = NNConv(hidden2, hidden3, self.edge_nn3, aggr=aggr_op)

        # Readout
        self.readout_psa = nn.Sequential(
            nn.Linear(hidden3 + node_in, 32),
            _get_activation(act),
            nn.Linear(32, num_outputs),
        )

        self.readout_pga = nn.Sequential(
            nn.Linear(hidden3 + node_in, 16),
            _get_activation(act),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_norm = (x - self.x_mean) / self.x_std
        e_norm = (edge_attr - self.e_mean) / self.e_std

        out = self.act(self.conv1(x_norm, edge_index, e_norm))
        out = self.act(self.conv2(out, edge_index, e_norm))
        out = self.act(self.conv3(out, edge_index, e_norm))

        out = torch.cat([out, x_norm], dim=1)
        psa_pred = self.readout_psa(out)
        pga_pred = self.readout_pga(out)
        return psa_pred, pga_pred


def save_gnn_checkpoint(
    path: str,
    model: nn.Module,
    norm_stats: Dict[str, torch.Tensor],
    periods: Optional[list] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Saves weights + normalisation stats + architecture metadata in one .pt file."""
    import os
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    ckpt = {
        'model_state': model.state_dict(),
        **{k: v.detach().cpu() for k, v in norm_stats.items()},
        'NUM_PERIODS': int(norm_stats['y_mean'].shape[0]),
        'PSA_COLS': list(periods) if periods is not None else None,
        'aggr_op': model.conv1.aggr if isinstance(model.conv1.aggr, str) else 'mean',
        'act': getattr(model, 'act_name', 'silu'),
        'arch': type(model).__name__,
    }
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_seismic_gnn(
    checkpoint_path: str,
    device: Optional[Union[str, torch.device]] = None,
    hidden1: Optional[int] = None,
    hidden2: Optional[int] = None,
    num_periods: Optional[int] = None,
    act: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Loads a SeismicGNN (2- or 3-layer) and its normalisation stats from a checkpoint.

    The architecture (depth and hidden sizes) is inferred from the weight shapes, so
    `hidden1` / `hidden2` are only needed to override it. If the checkpoint has more
    output periods than `num_periods`, the PSA head is sliced to the first `num_periods`.

    Returns (model in eval mode, norm_stats dict, full checkpoint dict).
    """
    device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = dict(ckpt["model_state"])
    num_periods = num_periods or ckpt.get("NUM_PERIODS", 90)
    aggr_op = ckpt.get("aggr_op", "mean")
    act_name = act or ckpt.get("act", "relu")

    head_w = state_dict.get("readout_psa.2.weight")
    if head_w is not None and head_w.shape[0] > num_periods:
        state_dict["readout_psa.2.weight"] = head_w[:num_periods]
        state_dict["readout_psa.2.bias"] = state_dict["readout_psa.2.bias"][:num_periods]

    y_mean, y_std = ckpt["y_mean"].to(device)[:num_periods], ckpt["y_std"].to(device)[:num_periods]
    norm_stats = {k: ckpt[k].to(device) for k in ["x_mean", "x_std", "e_mean", "e_std", "y_pga_mean", "y_pga_std"]}
    norm_stats.update({"y_mean": y_mean, "y_std": y_std})

    # NNConv root weights are stored as lin.weight [out, in]; infer sizes from them.
    h1 = hidden1 or state_dict["conv1.lin.weight"].shape[0]
    h2 = hidden2 or state_dict["conv2.lin.weight"].shape[0]
    common = dict(node_in=8, edge_dim=3, num_outputs=num_periods,
                  x_mean=norm_stats["x_mean"], x_std=norm_stats["x_std"],
                  e_mean=norm_stats["e_mean"], e_std=norm_stats["e_std"], aggr_op=aggr_op, act=act_name)
    if "conv3.lin.weight" in state_dict:
        model = SeismicGNN_3Layer(hidden1=h1, hidden2=h2, hidden3=state_dict["conv3.lin.weight"].shape[0], **common)
    else:
        model = SeismicGNN(hidden1=h1, hidden2=h2, **common)
    model = model.to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, norm_stats, ckpt
