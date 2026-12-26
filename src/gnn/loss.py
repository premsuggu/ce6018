"""
Loss functions for the Seismic GNN: dual-head data MSE, anchor (L2-SP) regularisation
for transfer learning, and the shared GMM physics penalty (src/common/physics.py).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..common.features import PSA_COLS, period_seconds
from ..common.physics import GMMPhysicsLoss


class DualMSELoss(nn.Module):
    """loss = alpha_psa * MSE(psa) + alpha_pga * MSE(pga), on standardized targets."""

    def __init__(self, alpha_psa: float = 1.0, alpha_pga: float = 1.0):
        super().__init__()
        self.alpha_psa = alpha_psa
        self.alpha_pga = alpha_pga
        self.criterion = nn.MSELoss()

    def forward(self, psa_pred, psa_true, pga_pred, pga_true) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_psa = self.criterion(psa_pred, psa_true)
        loss_pga = self.criterion(pga_pred, pga_true)
        return self.alpha_psa * loss_psa + self.alpha_pga * loss_pga, loss_psa, loss_pga


class AnchorLoss(nn.Module):
    """
    L2-SP anchor: mean squared distance of selected parameters from the pre-trained
    (source) weights. Limits drift / catastrophic forgetting when fine-tuning on a
    small regional catalogue.
    """

    def __init__(self, reference_model: nn.Module, modules: Optional[List[str]] = None):
        super().__init__()
        self.ref_params = {name: p.detach().clone() for name, p in reference_model.named_parameters()
                           if modules is None or any(m in name for m in modules)}

    def forward(self, current_model: nn.Module) -> torch.Tensor:
        device = next(current_model.parameters()).device
        loss = torch.zeros((), device=device)
        n = 0
        for name, p in current_model.named_parameters():
            if name in self.ref_params:
                loss = loss + torch.sum((p - self.ref_params[name].to(p.device)) ** 2)
                n += p.numel()
        return loss / max(n, 1)


def gnn_scenario_fn(model: nn.Module, norm_stats: Dict[str, torch.Tensor]):
    """
    Differentiable scenario predictor for physics probes.
    Each scenario is a node with a self-loop carrying the training-mean edge attributes
    (equivalent to a node surrounded by identical neighbours), so the prediction is the
    model's response to (Rjb, Vs30, Mw, mechanism) in a representative network context.
    Returns ln(Y) [K, 1 + P] ordered [PGA, PSA...].
    """
    def fn(rjb, vs30, mw, fault):
        device = next(model.parameters()).device
        rjb, vs30, mw, fault = (t.to(device) for t in (rjb, vs30, mw, fault))
        x = torch.cat([rjb[:, None], torch.log(rjb)[:, None], vs30[:, None], torch.log(vs30)[:, None],
                       mw[:, None], fault], dim=1)
        k = x.shape[0]
        idx = torch.arange(k, device=device)
        edge_index = torch.stack([idx, idx])
        edge_attr = norm_stats['e_mean'].to(device).unsqueeze(0).expand(k, -1)
        psa, pga = model(x, edge_index, edge_attr)
        psa_ln = psa * norm_stats['y_std'].to(device) + norm_stats['y_mean'].to(device)
        pga_ln = pga * norm_stats['y_pga_std'].to(device) + norm_stats['y_pga_mean'].to(device)
        return torch.cat([pga_ln, psa_ln], dim=1)
    return fn


class PhysicsPINNLoss(nn.Module):
    """
    GNN adapter for the shared GMM physics penalty (P1-P7, zero-margin hinges; no
    fault-mechanism ordering). Call as `loss = PhysicsPINNLoss(...)(model)`; the
    per-rule breakdown of the last call is stored in `self.last_logs`.

    `y_mean/y_std/y_pga_mean/y_pga_std` are the target statistics used to de-standardise
    the model outputs; `e_mean` the edge-attribute mean used for the probe self-loops.
    """

    def __init__(
        self,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
        e_mean: torch.Tensor,
        y_pga_mean: torch.Tensor,
        y_pga_std: torch.Tensor,
        periods: Optional[Sequence[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        w_smooth: float = 0.0,
        r_max: float = 300.0,
    ):
        super().__init__()
        n_out = int(y_mean.shape[0])
        periods = list(periods) if periods is not None else PSA_COLS[:n_out]
        self.norm_stats = {'y_mean': y_mean.detach(), 'y_std': y_std.detach(), 'e_mean': e_mean.detach(),
                           'y_pga_mean': y_pga_mean.detach(), 'y_pga_std': y_pga_std.detach()}
        self.core = GMMPhysicsLoss(period_seconds(periods), weights=weights, w_smooth=w_smooth, r_max=r_max)
        self.last_logs: Dict[str, float] = {}

    def forward(self, model: nn.Module) -> torch.Tensor:
        device = next(model.parameters()).device
        self.core.to(device)
        total, self.last_logs = self.core(gnn_scenario_fn(model, self.norm_stats))
        return total
