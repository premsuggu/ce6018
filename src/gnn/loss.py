"""
Loss functions and Physics-Informed Neural Network (PINN) regularization for GNN.
Reference: Cell 5 & Cell 11 of others/gnn/GNN.ipynb.
"""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualMSELoss(nn.Module):
    """
    Combined Mean Squared Error loss for multi-period PSA and single PGA predictions.
    Computes: loss = (alpha_psa * loss_psa) + (alpha_pga * loss_pga)
    """

    def __init__(self, alpha_psa: float = 1.0, alpha_pga: float = 1.0):
        super().__init__()
        self.alpha_psa = alpha_psa
        self.alpha_pga = alpha_pga
        self.criterion = nn.MSELoss()

    def forward(
        self,
        psa_pred: torch.Tensor,
        psa_true: torch.Tensor,
        pga_pred: torch.Tensor,
        pga_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_psa = self.criterion(psa_pred, psa_true)
        loss_pga = self.criterion(pga_pred, pga_true)
        total_loss = (self.alpha_psa * loss_psa) + (self.alpha_pga * loss_pga)
        return total_loss, loss_psa, loss_pga


class PhysicsPINNLoss(nn.Module):
    """
    Physics-Informed Regularization Loss for Seismic GNN.
    Evaluates synthetic scenarios using a 3-node ring topology graph to enforce:
    1. Site Class Amplification: Soft soil (Vs30=120) > Rock (Vs30=760) > Hard rock (Vs30=1160).
    2. Fault Mechanism Ordering: Reverse (RS) > Strike-Slip (SS) > Normal (NM) on short periods.
    """

    def __init__(
        self,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        e_mean: torch.Tensor,
        n_syn: int = 16,
        margin_v1: float = 0.01,
        margin_v2: float = 0.005,
        margin_f: float = 0.15,
    ):
        super().__init__()
        self.register_buffer('y_mean', y_mean)
        self.register_buffer('y_std', y_std)
        self.register_buffer('e_mean', e_mean)
        self.n_syn = n_syn
        self.margin_v1 = margin_v1
        self.margin_v2 = margin_v2
        self.margin_f = margin_f

        # 3-node ring topology graph for evaluating isolated station scenarios
        # Edge indices for complete bidirectional ring: 0<->1, 1<->2, 2<->0
        self.register_buffer(
            'ring_edge_index',
            torch.tensor([[0, 1, 1, 2, 2, 0],
                          [1, 0, 2, 1, 0, 2]], dtype=torch.long)
        )

    def forward(self, model: nn.Module) -> torch.Tensor:
        device = self.y_mean.device

        # Randomly sample within extrapolation boundaries
        Rjb_syn = torch.empty(self.n_syn, device=device).uniform_(15.0, 30.0)
        Mw_syn = torch.empty(self.n_syn, device=device).uniform_(6.5, 7.5)

        def build_x(vs_val: float, fault_type: Optional[str] = None) -> torch.Tensor:
            x = torch.zeros(self.n_syn, 8, device=device)
            x[:, 0] = Rjb_syn
            x[:, 1] = torch.log(Rjb_syn)
            vs_t = torch.full((self.n_syn,), vs_val, device=device)
            x[:, 2] = vs_t
            x[:, 3] = torch.log(vs_t)
            x[:, 4] = Mw_syn

            if fault_type is None:
                faults_idx = torch.randint(0, 4, (self.n_syn,), device=device)
                x[:, 5] = (faults_idx == 0).float()  # SS
                x[:, 6] = (faults_idx == 1).float()  # RS
                x[:, 7] = (faults_idx == 2).float()  # NM
            else:
                x[:, 5] = float(fault_type == 'SS')
                x[:, 6] = float(fault_type == 'RS')
                x[:, 7] = float(fault_type == 'NM')
            return x

        x_soft120 = build_x(120.0)
        x_rock760 = build_x(760.0)
        x_hard1160 = build_x(1160.0)

        x_fault_SS = build_x(760.0, fault_type='SS')
        x_fault_RS = build_x(760.0, fault_type='RS')
        x_fault_NM = build_x(760.0, fault_type='NM')
        x_fault_UN = build_x(760.0, fault_type='UN')

        ring_edge_index = self.ring_edge_index.to(device)
        e_mean_val = self.e_mean.to(device).unsqueeze(0).expand(6, -1)
        num_periods = len(self.y_mean)
        period_weights = torch.linspace(0.1, 1.0, num_periods, device=device)
        short_period_weights = torch.linspace(3.0, 0.5, num_periods, device=device)

        loss_phys_accum = torch.tensor(0.0, device=device)

        for i in range(self.n_syn):
            def get_log_psa(x_feat: torch.Tensor) -> torch.Tensor:
                x_3 = x_feat.unsqueeze(0).expand(3, -1)
                psa_pred, _ = model(x_3, ring_edge_index, e_mean_val)
                return (psa_pred[0] * self.y_std) + self.y_mean

            log_psa_120 = get_log_psa(x_soft120[i])
            log_psa_760 = get_log_psa(x_rock760[i])
            log_psa_1160 = get_log_psa(x_hard1160[i])

            log_psa_SS = get_log_psa(x_fault_SS[i])
            log_psa_RS = get_log_psa(x_fault_RS[i])
            log_psa_NM = get_log_psa(x_fault_NM[i])
            log_psa_UN = get_log_psa(x_fault_UN[i])

            # Soil amplification penalties: softer soil must yield higher PSA than harder rock
            diff_v1 = log_psa_760 - log_psa_120 + self.margin_v1
            diff_v2 = log_psa_1160 - log_psa_760 + self.margin_v2

            weighted_diff_v1 = F.relu(diff_v1) * period_weights
            weighted_diff_v2 = F.relu(diff_v2) * period_weights

            # Mechanism ordering penalties: Reverse > Strike-Slip > Normal
            diff_f1 = log_psa_SS - log_psa_RS + self.margin_f
            diff_f2 = log_psa_NM - log_psa_SS + self.margin_f
            diff_f3 = log_psa_UN - log_psa_NM + self.margin_f

            loss_f_weighted = (F.relu(diff_f1) + F.relu(diff_f2) + F.relu(diff_f3)) * short_period_weights

            loss_phys_accum = loss_phys_accum + (
                weighted_diff_v1.mean() + weighted_diff_v2.mean() + loss_f_weighted.mean()
            )

        return loss_phys_accum / self.n_syn
