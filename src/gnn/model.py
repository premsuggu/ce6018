"""
Seismic Graph Neural Network (GNN) model architectures.
Exact implementation from others/gnn/GNN.ipynb.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv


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
        num_outputs: int = 106,
        x_mean: Optional[torch.Tensor] = None,
        x_std: Optional[torch.Tensor] = None,
        e_mean: Optional[torch.Tensor] = None,
        e_std: Optional[torch.Tensor] = None,
        aggr_op: str = 'mean',
    ):
        super().__init__()

        # Normalisation buffers (saved and loaded with model state_dict)
        self.register_buffer('x_mean', x_mean if x_mean is not None else torch.zeros(node_in))
        self.register_buffer('x_std', x_std if x_std is not None else torch.ones(node_in))
        self.register_buffer('e_mean', e_mean if e_mean is not None else torch.zeros(edge_dim))
        self.register_buffer('e_std', e_std if e_std is not None else torch.ones(edge_dim))

        # Edge MLPs: map edge features → per-edge weight matrices
        self.edge_nn1 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, node_in * hidden1),
        )

        self.edge_nn2 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, hidden1 * hidden2),
        )

        # NNConv message-passing layers
        self.conv1 = NNConv(node_in, hidden1, self.edge_nn1, aggr=aggr_op)
        self.conv2 = NNConv(hidden1, hidden2, self.edge_nn2, aggr=aggr_op)

        # Readout: node embedding -> PSA predictions for ALL periods
        self.readout_psa = nn.Sequential(
            nn.Linear(hidden2 + node_in, 64),
            nn.ReLU(),
            nn.Linear(64, num_outputs),
        )

        # Readout: node embedding → PGA prediction
        self.readout_pga = nn.Sequential(
            nn.Linear(hidden2 + node_in, 32),
            nn.ReLU(),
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
        out = F.relu(self.conv1(x_norm, edge_index, e_norm))
        out = F.relu(self.conv2(out, edge_index, e_norm))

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
        num_outputs: int = 106,
        x_mean: Optional[torch.Tensor] = None,
        x_std: Optional[torch.Tensor] = None,
        e_mean: Optional[torch.Tensor] = None,
        e_std: Optional[torch.Tensor] = None,
        aggr_op: str = 'mean',
    ):
        super().__init__()
        self.register_buffer('x_mean', x_mean if x_mean is not None else torch.zeros(node_in))
        self.register_buffer('x_std', x_std if x_std is not None else torch.ones(node_in))
        self.register_buffer('e_mean', e_mean if e_mean is not None else torch.zeros(edge_dim))
        self.register_buffer('e_std', e_std if e_std is not None else torch.ones(edge_dim))

        # Layer 1
        self.edge_nn1 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, node_in * hidden1),
        )
        self.conv1 = NNConv(node_in, hidden1, self.edge_nn1, aggr=aggr_op)

        # Layer 2
        self.edge_nn2 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, hidden1 * hidden2),
        )
        self.conv2 = NNConv(hidden1, hidden2, self.edge_nn2, aggr=aggr_op)

        # Layer 3
        self.edge_nn3 = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.ReLU(),
            nn.Linear(32, hidden2 * hidden3),
        )
        self.conv3 = NNConv(hidden2, hidden3, self.edge_nn3, aggr=aggr_op)

        # Readout
        self.readout_psa = nn.Sequential(
            nn.Linear(hidden3 + node_in, 32),
            nn.ReLU(),
            nn.Linear(32, num_outputs),
        )

        self.readout_pga = nn.Sequential(
            nn.Linear(hidden3 + node_in, 16),
            nn.ReLU(),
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

        out = F.relu(self.conv1(x_norm, edge_index, e_norm))
        out = F.relu(self.conv2(out, edge_index, e_norm))
        out = F.relu(self.conv3(out, edge_index, e_norm))

        out = torch.cat([out, x_norm], dim=1)
        psa_pred = self.readout_psa(out)
        pga_pred = self.readout_pga(out)
        return psa_pred, pga_pred
