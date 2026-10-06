"""
Loss functions and Physics-Informed Neural Network (PINN) regularization for GNN.
Reference: Cell 5 & Cell 11 of others/gnn/GNN.ipynb and physics-informed transfer learning.
"""

from typing import Dict, List, Optional, Tuple, Union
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


class AnchorLoss(nn.Module):
    """
    Elastic Weight Consolidation / Anchor Loss against pre-trained reference model weights.
    Penalizes drift from pre-trained representations to prevent catastrophic forgetting
    when fine-tuning on small regional catalogs (e.g. Himalaya).
    """

    def __init__(self, reference_model: nn.Module, modules: Optional[List[str]] = None):
        super().__init__()
        self.ref_params = {}
        for name, param in reference_model.named_parameters():
            if modules is None or any(m in name for m in modules):
                self.ref_params[name] = param.detach().clone()

    def forward(self, current_model: nn.Module) -> torch.Tensor:
        device = next(current_model.parameters()).device
        loss = torch.tensor(0.0, device=device)
        total_elements = 0
        for name, param in current_model.named_parameters():
            if name in self.ref_params:
                ref = self.ref_params[name].to(param.device)
                loss = loss + torch.sum((param - ref) ** 2)
                total_elements += param.numel()
        return loss / max(total_elements, 1)


class PhysicsPINNLoss(nn.Module):
    """
    Comprehensive Physics-Informed Regularization Loss for Seismic GNN.
    Evaluates synthetic scenarios on a standardized ring topology graph in a single
    vectorized pass to enforce:
    1. Multi-Soil Distance Decay Monotonicity: d(ln Y)/d(Rjb) <= 0 across all Vs30 classes.
    2. Curvature / Anti-Hook Regularization: d^2(ln Y)/d(Rjb)^2 >= 0 (no upward hooks at far distances).
    3. Multi-Distance Magnitude Monotonicity: d(ln Y)/d(Mw) > 0 across near, intermediate, and far distances.
    4. Extended Site Class Impedance Amplification: ln Y(Vs30_low) > ln Y(Vs30_high) (150 to 1500 m/s).
    5. Fault Mechanism Ordering: Reverse (RS) >= Strike-Slip (SS) >= Normal (NM) across multiple distances.
    """

    def __init__(
        self,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        e_mean: torch.Tensor,
        y_pga_mean: Optional[torch.Tensor] = None,
        y_pga_std: Optional[torch.Tensor] = None,
        margin_dist: float = 0.01,
        margin_mag: float = 0.03,
        margin_site: float = 0.03,
        margin_fault: float = 0.10,
        weight_dist: float = 2.0,
        weight_curv: float = 1.0,
        weight_mag: float = 2.0,
        weight_site: float = 2.0,
        weight_fault: float = 5.0,
        **kwargs,
    ):
        super().__init__()
        self.register_buffer('y_mean', y_mean)
        self.register_buffer('y_std', y_std)
        self.register_buffer('e_mean', e_mean)
        self.register_buffer('y_pga_mean', y_pga_mean if y_pga_mean is not None else y_mean[0:1])
        self.register_buffer('y_pga_std', y_pga_std if y_pga_std is not None else y_std[0:1])

        self.margin_dist = margin_dist
        self.margin_mag = margin_mag
        self.margin_site = margin_site
        self.margin_fault = margin_fault

        self.weight_dist = weight_dist
        self.weight_curv = weight_curv
        self.weight_mag = weight_mag
        self.weight_site = weight_site
        self.weight_fault = weight_fault

    def _eval_nodes(
        self,
        model: nn.Module,
        feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Vectorized evaluation of [K, 8] synthetic feature nodes on K disconnected
        3-node ring topology subgraphs using dataset mean edge attributes.
        """
        K = feats.shape[0]
        device = feats.device

        # Repeat each node 3 times: [3*K, 8]
        x_expanded = feats.repeat_interleave(3, dim=0)

        # Ring edges for K disconnected 3-node subgraphs
        ring_base = torch.tensor([[0, 1, 1, 2, 2, 0],
                                  [1, 0, 2, 1, 0, 2]], dtype=torch.long, device=device)
        offsets = (torch.arange(K, device=device) * 3).view(-1, 1, 1)
        edge_index = (ring_base.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
        edge_attr = self.e_mean.to(device).unsqueeze(0).expand(edge_index.shape[1], -1)

        psa_p, pga_p = model(x_expanded, edge_index, edge_attr)
        idx = torch.arange(0, 3 * K, 3, device=device)

        # Denormalize to natural log space
        psa_log = (psa_p[idx] * self.y_std.to(device)) + self.y_mean.to(device)
        pga_log = (pga_p[idx] * self.y_pga_std.to(device)) + self.y_pga_mean.to(device)
        return psa_log, pga_log

    def forward(self, model: nn.Module) -> torch.Tensor:
        device = self.y_mean.device

        # ------------------------------------------------------------------
        # 1. Multi-Soil Distance Decay Monotonicity & Anti-Hook Curvature Probes
        # ------------------------------------------------------------------
        dists = [5.0, 15.0, 30.0, 60.0, 120.0, 200.0, 300.0]
        mws_dist = [5.5, 6.5, 7.5]
        vs_dist = [270.0, 480.0, 760.0, 1100.0]
        feats_dist = []
        for v in vs_dist:
            for mw in mws_dist:
                for r in dists:
                    feats_dist.append([
                        r, torch.log(torch.tensor(r)).item(),
                        v, torch.log(torch.tensor(v)).item(),
                        mw, 0.0, 1.0, 0.0
                    ])

        feats_dist_t = torch.tensor(feats_dist, dtype=torch.float32, device=device)
        psa_d, pga_d = self._eval_nodes(model, feats_dist_t)
        psa_d = psa_d.view(len(vs_dist), len(mws_dist), len(dists), -1)
        pga_d = pga_d.view(len(vs_dist), len(mws_dist), len(dists), -1)

        # Monotonicity: ln Y(R_{i+1}) <= ln Y(R_i)
        diff_psa_d = psa_d[:, :, 1:, :] - psa_d[:, :, :-1, :] + self.margin_dist
        diff_pga_d = pga_d[:, :, 1:, :] - pga_d[:, :, :-1, :] + self.margin_dist
        loss_dist = F.relu(diff_psa_d).mean() + F.relu(diff_pga_d).mean()

        # Curvature: (Y_{i+2} - Y_{i+1}) - (Y_{i+1} - Y_i) > 0 implies upward hook / convex bend
        curv_psa = (psa_d[:, :, 2:, :] - psa_d[:, :, 1:-1, :]) - (psa_d[:, :, 1:-1, :] - psa_d[:, :, :-2, :])
        curv_pga = (pga_d[:, :, 2:, :] - pga_d[:, :, 1:-1, :]) - (pga_d[:, :, 1:-1, :] - pga_d[:, :, :-2, :])
        loss_curv = F.relu(curv_psa).mean() + F.relu(curv_pga).mean()

        # ------------------------------------------------------------------
        # 2. Multi-Distance & Multi-Soil Magnitude Scaling Monotonicity Probes
        # ------------------------------------------------------------------
        mag_mws = [4.5, 5.2, 6.0, 6.8, 7.6]
        mag_dists = [15.0, 50.0, 120.0, 220.0, 300.0]
        mag_vs = [270.0, 760.0]
        feats_mag = []
        for v in mag_vs:
            for r in mag_dists:
                for mw in mag_mws:
                    feats_mag.append([
                        r, torch.log(torch.tensor(r)).item(),
                        v, torch.log(torch.tensor(v)).item(),
                        mw, 0.0, 1.0, 0.0
                    ])

        feats_mag_t = torch.tensor(feats_mag, dtype=torch.float32, device=device)
        psa_m, pga_m = self._eval_nodes(model, feats_mag_t)
        psa_m = psa_m.view(len(mag_vs), len(mag_dists), len(mag_mws), -1)
        pga_m = pga_m.view(len(mag_vs), len(mag_dists), len(mag_mws), -1)

        # Monotonicity: ln Y(Mw_i) <= ln Y(Mw_{i+1}) -> diff = Y_i - Y_{i+1} + margin
        diff_psa_m = psa_m[:, :, :-1, :] - psa_m[:, :, 1:, :] + self.margin_mag
        diff_pga_m = pga_m[:, :, :-1, :] - pga_m[:, :, 1:, :] + self.margin_mag
        loss_mag = F.relu(diff_psa_m).mean() + F.relu(diff_pga_m).mean()

        # ------------------------------------------------------------------
        # 3. Multi-Distance Site Class Amplification Probes (Soft Soil > Hard Rock)
        # ------------------------------------------------------------------
        vs_vals = [150.0, 270.0, 480.0, 760.0, 1068.0, 1500.0]
        site_dists = [15.0, 50.0, 150.0]
        feats_site = []
        for r in site_dists:
            for v in vs_vals:
                feats_site.append([
                    r, torch.log(torch.tensor(r)).item(),
                    v, torch.log(torch.tensor(v)).item(),
                    6.5, 0.0, 1.0, 0.0
                ])

        feats_site_t = torch.tensor(feats_site, dtype=torch.float32, device=device)
        psa_s, pga_s = self._eval_nodes(model, feats_site_t)
        psa_s = psa_s.view(len(site_dists), len(vs_vals), -1)
        pga_s = pga_s.view(len(site_dists), len(vs_vals), -1)

        # As Vs30 increases, ground motion must decrease
        diff_psa_s = psa_s[:, 1:, :] - psa_s[:, :-1, :] + self.margin_site
        diff_pga_s = pga_s[:, 1:, :] - pga_s[:, :-1, :] + self.margin_site
        loss_site = (F.relu(diff_psa_s) ** 2).mean() + (F.relu(diff_pga_s) ** 2).mean()

        # ------------------------------------------------------------------
        # 4. Multi-Distance & Multi-Soil Fault Mechanism Ordering Probes (Reverse >= Strike-Slip >= Normal)
        # ------------------------------------------------------------------
        mechs = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # RS, SS, NM
        fault_dists = [10.0, 30.0, 100.0]
        fault_vs = [270.0, 760.0]
        feats_f = []
        for v in fault_vs:
            for r in fault_dists:
                for ss, rs, nm in mechs:
                    feats_f.append([
                        r, torch.log(torch.tensor(r)).item(),
                        v, torch.log(torch.tensor(v)).item(),
                        6.5, ss, rs, nm
                    ])

        feats_f_t = torch.tensor(feats_f, dtype=torch.float32, device=device)
        psa_f, pga_f = self._eval_nodes(model, feats_f_t)
        psa_f = psa_f.view(len(fault_vs) * len(fault_dists), len(mechs), -1)
        pga_f = pga_f.view(len(fault_vs) * len(fault_dists), len(mechs), -1)

        # Reverse >= Strike-Slip and Strike-Slip >= Normal
        diff_f1_psa = psa_f[:, 1, :] - psa_f[:, 0, :] + self.margin_fault
        diff_f2_psa = psa_f[:, 2, :] - psa_f[:, 1, :] + self.margin_fault
        diff_f1_pga = pga_f[:, 1, :] - pga_f[:, 0, :] + self.margin_fault
        diff_f2_pga = pga_f[:, 2, :] - pga_f[:, 1, :] + self.margin_fault

        loss_fault = (
            (F.relu(diff_f1_psa) ** 2 + F.relu(diff_f1_psa)).mean() +
            (F.relu(diff_f2_psa) ** 2 + F.relu(diff_f2_psa)).mean() +
            (F.relu(diff_f1_pga) ** 2 + F.relu(diff_f1_pga)).mean() +
            (F.relu(diff_f2_pga) ** 2 + F.relu(diff_f2_pga)).mean() +
            F.relu(diff_f1_psa).max() + F.relu(diff_f2_psa).max()
        )

        # Combined Physical Loss
        total_pinn = (
            (self.weight_dist * loss_dist) +
            (self.weight_curv * loss_curv) +
            (self.weight_mag * loss_mag) +
            (self.weight_site * loss_site) +
            (self.weight_fault * loss_fault)
        )
        return total_pinn
