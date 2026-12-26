"""
Losses for TabNet ground motion models: log-domain MSE, spectral smoothness, and the
shared GMM physics penalty (src/common/physics.py) through a TabNet scenario adapter.
"""

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..common.features import PSA_COLS, period_seconds
from ..common.physics import GMMPhysicsLoss

LN10 = float(np.log(10.0))


class LogDomainMSELoss(nn.Module):
    """MSE in log10 space; if `unscale_scale` is given, scaled residuals are rescaled first."""

    def __init__(self, unscale_scale: Optional[torch.Tensor] = None):
        super().__init__()
        if unscale_scale is not None:
            self.register_buffer('scale', unscale_scale.unsqueeze(0))
        else:
            self.scale = None

    def forward(self, y_pred_scaled: torch.Tensor, y_true_scaled: torch.Tensor) -> torch.Tensor:
        diff = y_pred_scaled - y_true_scaled
        if self.scale is not None:
            diff = diff * self.scale
        return torch.mean(diff ** 2)


class SpectralSmoothnessLoss(nn.Module):
    """
    Mean squared second derivative of log10 PSA with respect to ln(T) across the PSA
    channels (PGA at index `sa_start_idx - 1` excluded). The non-uniform period spacing
    is honoured when `periods_s` is given; otherwise unit spacing is assumed.
    """

    def __init__(
        self,
        scaler_y_mean: Optional[Union[np.ndarray, torch.Tensor]] = None,
        scaler_y_std: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sa_start_idx: int = 1,
        periods_s: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.sa_start_idx = sa_start_idx
        if scaler_y_mean is not None and scaler_y_std is not None:
            self.register_buffer('y_mean', torch.as_tensor(scaler_y_mean, dtype=torch.float32).unsqueeze(0))
            self.register_buffer('y_std', torch.as_tensor(scaler_y_std, dtype=torch.float32).unsqueeze(0))
        else:
            self.y_mean = None
            self.y_std = None
        if periods_s is not None:
            self.register_buffer('lnT', torch.as_tensor(np.log(periods_s), dtype=torch.float32))
        else:
            self.lnT = None

    def forward(self, y_pred: torch.Tensor, is_scaled: bool = True) -> torch.Tensor:
        y = y_pred * self.y_std + self.y_mean if (is_scaled and self.y_mean is not None) else y_pred
        sa = y[:, self.sa_start_idx:]
        if sa.shape[1] < 3:
            return torch.zeros((), device=y_pred.device)
        if self.lnT is None or self.lnT.numel() != sa.shape[1]:
            return torch.mean((sa[:, 2:] - 2.0 * sa[:, 1:-1] + sa[:, :-2]) ** 2)
        x = self.lnT
        h1, h2 = x[1:-1] - x[:-2], x[2:] - x[1:-1]
        d2 = 2.0 * ((sa[:, 2:] - sa[:, 1:-1]) / h2 - (sa[:, 1:-1] - sa[:, :-2]) / h1) / (h1 + h2)
        return torch.mean(d2 ** 2)


def tabnet_scenario_fn(network: nn.Module, x_mean, x_std, y_mean, y_std):
    """
    Differentiable scenario predictor for physics probes. Probes run with the network in
    eval mode (Ghost BatchNorm uses running statistics, so probe predictions match
    inference) while gradients still flow. Returns ln(Y) [K, 1 + P] ordered [PGA, PSA...].
    """
    def fn(rjb, vs30, mw, fault):
        dev = x_mean.device
        rjb, vs30, mw, fault = (t.to(dev) for t in (rjb, vs30, mw, fault))
        x = torch.cat([rjb[:, None], torch.log10(rjb)[:, None], vs30[:, None], torch.log10(vs30)[:, None],
                       mw[:, None], fault], dim=1)
        was_training = network.training
        network.eval()
        try:
            out = network((x - x_mean) / x_std)
            out = out[0] if isinstance(out, tuple) else out
        finally:
            if was_training:
                network.train()
        return (out * y_std + y_mean) * LN10
    return fn


class TabNetPhysicsLoss(nn.Module):
    """
    TabNet adapter for the shared GMM physics penalty (P1-P7, zero-margin hinges; no
    fault-mechanism ordering). `forward(network)` returns (total, per-rule logs).
    """

    def __init__(
        self,
        scaler_X_mean: Union[np.ndarray, torch.Tensor],
        scaler_X_std: Union[np.ndarray, torch.Tensor],
        scaler_y_mean: Union[np.ndarray, torch.Tensor],
        scaler_y_std: Union[np.ndarray, torch.Tensor],
        periods: Optional[Sequence[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        w_smooth: float = 0.0,
        r_max: float = 300.0,
    ):
        super().__init__()
        as_t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32).unsqueeze(0)
        self.register_buffer('x_mean', as_t(scaler_X_mean))
        self.register_buffer('x_std', as_t(scaler_X_std))
        self.register_buffer('y_mean', as_t(scaler_y_mean))
        self.register_buffer('y_std', as_t(scaler_y_std))
        n_psa = self.y_mean.shape[1] - 1
        periods = list(periods) if periods is not None else PSA_COLS[:n_psa]
        self.core = GMMPhysicsLoss(period_seconds(periods), weights=weights, w_smooth=w_smooth, r_max=r_max)

    def forward(self, network: nn.Module) -> Tuple[torch.Tensor, Dict[str, float]]:
        fn = tabnet_scenario_fn(network, self.x_mean, self.x_std, self.y_mean, self.y_std)
        return self.core(fn)
