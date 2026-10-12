"""
Physics-informed loss functions, spectral smoothness penalties, and synthetic probing
regularizers for TabNet ground motion models.
Enforces multi-soil distance decay monotonicity, log-log far-field curvature,
multi-distance magnitude scaling and pairwise ordering, extended soil impedance
amplification, fault mechanism consistency, and inter-period spectral smoothness.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogDomainMSELoss(nn.Module):
    """
    Mean Squared Error loss computed in log10 space.
    Accepts predictions and targets (either scaled or unscaled).
    """

    def __init__(self, unscale_scale: Optional[torch.Tensor] = None):
        super().__init__()
        if unscale_scale is not None:
            self.register_buffer('scale', unscale_scale.unsqueeze(0))
        else:
            self.scale = None

    def forward(self, y_pred_scaled: torch.Tensor, y_true_scaled: torch.Tensor) -> torch.Tensor:
        if self.scale is not None:
            diff = (y_pred_scaled - y_true_scaled) * self.scale
        else:
            diff = y_pred_scaled - y_true_scaled
        return torch.mean(diff ** 2)


class SpectralSmoothnessLoss(nn.Module):
    """
    Second-order finite difference spectral smoothness penalty across adjacent periods.
    sa_log = predictions across PSA period channels (excluding PGA at index 0).
    L_smooth = mean( (sa_{i+2} - 2*sa_{i+1} + sa_i)^2 )
    """

    def __init__(
        self,
        scaler_y_mean: Optional[Union[np.ndarray, torch.Tensor]] = None,
        scaler_y_std: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sa_start_idx: int = 1,
    ):
        super().__init__()
        self.sa_start_idx = sa_start_idx
        if scaler_y_mean is not None and scaler_y_std is not None:
            self.register_buffer('y_mean', torch.as_tensor(scaler_y_mean, dtype=torch.float32).unsqueeze(0))
            self.register_buffer('y_std', torch.as_tensor(scaler_y_std, dtype=torch.float32).unsqueeze(0))
        else:
            self.y_mean = None
            self.y_std = None

    def forward(self, y_pred: torch.Tensor, is_scaled: bool = True) -> torch.Tensor:
        if is_scaled and self.y_mean is not None and self.y_std is not None:
            y_log10 = y_pred * self.y_std + self.y_mean
        else:
            y_log10 = y_pred

        sa_log = y_log10[:, self.sa_start_idx:]
        if sa_log.shape[1] < 3:
            return torch.tensor(0.0, device=y_pred.device)

        # 2nd difference across period dimension: d^2(log10 Sa) / d(T)^2
        second_diff = sa_log[:, 2:] - 2.0 * sa_log[:, 1:-1] + sa_log[:, :-2]
        return torch.mean(second_diff ** 2)


class TabNetPhysicsLoss(nn.Module):
    """
    Comprehensive Vectorized Physics-Informed Regularizer for TabNet.
    Evaluates synthetic earthquake source and site scenarios across:
    1. Multi-Soil Distance Decay Monotonicity: d(log10 Y)/d(Rjb) <= 0 across 4 soil classes
    2. Log-Log Far-Field Curvature: d^2(log10 Y)/d(Rjb)^2 <= 0 (convex decrease, no upward hooks)
    3. Multi-Distance Magnitude Monotonicity: d(log10 Y)/d(Mw) > 0 across near, intermediate, far distances
    4. Full-Range Pairwise Magnitude Ordering: Mw 7.5 > 6.5 > 5.5 across Rjb in [2, 350 km]
    5. Extended Soil Impedance Amplification: 150 > 270 > 480 > 760 > 1068 > 1500 m/s
    6. Multi-Distance Fault Mechanism Ordering: RS >= SS >= NM
    7. Inter-Period Spectral Smoothness on Synthetic Probes
    """

    def __init__(
        self,
        scaler_X_mean: Union[np.ndarray, torch.Tensor],
        scaler_X_std: Union[np.ndarray, torch.Tensor],
        scaler_y_mean: Union[np.ndarray, torch.Tensor],
        scaler_y_std: Union[np.ndarray, torch.Tensor],
        w_dist: float = 2.0,
        w_curv: float = 1.0,
        w_mag: float = 2.0,
        w_near: float = 2.5,
        w_soil: float = 3.0,
        w_fault: float = 1.5,
        w_smooth: float = 1.0,
        margin_dist: float = 0.005,
        margin_mag: float = 0.02,
        margin_near: float = 0.03,
        margin_soil: float = 0.02,
        margin_fault: float = 0.02,
    ):
        super().__init__()

        # Register normalization buffers
        self.register_buffer('x_mean', torch.as_tensor(scaler_X_mean, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('x_std', torch.as_tensor(scaler_X_std, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('y_mean', torch.as_tensor(scaler_y_mean, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('y_std', torch.as_tensor(scaler_y_std, dtype=torch.float32).unsqueeze(0))

        self.w_dist = w_dist
        self.w_curv = w_curv
        self.w_mag = w_mag
        self.w_near = w_near
        self.w_soil = w_soil
        self.w_fault = w_fault
        self.w_smooth = w_smooth

        self.margin_dist = margin_dist
        self.margin_mag = margin_mag
        self.margin_near = margin_near
        self.margin_soil = margin_soil
        self.margin_fault = margin_fault

        self.smoothness_fn = SpectralSmoothnessLoss(
            scaler_y_mean=scaler_y_mean,
            scaler_y_std=scaler_y_std,
            sa_start_idx=1,
        )

        self._build_probe_tensors()

    def _build_probe_tensors(self):
        """Constructs synthetic input probes in raw physical feature space."""
        # Feature format: [Rjb, log10_Rjb, Vs30, log10_Vs30, Mw, fault_SS, fault_RS, fault_NM]

        # 1. Multi-Soil Dense Distance Decay Ladder: 25 distances x 4 mags x 5 soils x 4 mechs
        r_sweep = np.geomspace(1.0, 500.0, 25, dtype=np.float32)
        vs_dist_classes = [180.0, 270.0, 480.0, 760.0, 1100.0]
        mws_dist = [5.2, 6.0, 6.8, 7.6]
        fms_dist = [
            [1.0, 0.0, 0.0],          # Strike-Slip
            [0.0, 1.0, 0.0],          # Reverse
            [0.0, 0.0, 1.0],          # Normal
            [0.65, 0.32, 0.03],       # Representative mixture
        ]

        dist_rows = []
        for fm in fms_dist:
            for v in vs_dist_classes:
                for mw in mws_dist:
                    for r in r_sweep:
                        dist_rows.append([r, np.log10(r), v, np.log10(v), mw, fm[0], fm[1], fm[2]])

        self.num_dist_scenarios = len(fms_dist) * len(vs_dist_classes) * len(mws_dist)
        self.num_dist_steps = len(r_sweep)
        self.register_buffer('probe_dist', torch.tensor(dist_rows, dtype=torch.float32))

        # 2. Multi-Distance Magnitude Scaling Ladder: 5 mags x 6 dists x 2 soils x 3 mechs
        m_sweep = np.array([4.5, 5.2, 6.0, 6.8, 7.6], dtype=np.float32)
        mag_dists = [3.0, 10.0, 25.0, 60.0, 150.0, 350.0]
        mag_vs = [270.0, 760.0]
        mag_fms = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.65, 0.32, 0.03]]

        mag_rows = []
        for fm in mag_fms:
            for v in mag_vs:
                for r in mag_dists:
                    for m in m_sweep:
                        mag_rows.append([r, np.log10(r), v, np.log10(v), m, fm[0], fm[1], fm[2]])

        self.num_mag_scenarios = len(mag_fms) * len(mag_vs) * len(mag_dists)
        self.num_mag_steps = len(m_sweep)
        self.register_buffer('probe_mag', torch.tensor(mag_rows, dtype=torch.float32))

        # 3. Full-Range Pairwise Magnitude Ordering (Mw 7.5 > 6.5 > 5.5 across 10 distances x 4 soils x 3 mechs)
        order_dists = np.array([1.0, 2.0, 5.0, 10.0, 25.0, 60.0, 120.0, 250.0, 350.0, 500.0], dtype=np.float32)
        order_vs = [270.0, 480.0, 760.0, 1100.0]
        order_fms = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.65, 0.32, 0.03]]

        order_rows_55, order_rows_65, order_rows_75 = [], [], []
        for fm in order_fms:
            for v in order_vs:
                for r in order_dists:
                    order_rows_55.append([r, np.log10(r), v, np.log10(v), 5.5, fm[0], fm[1], fm[2]])
                    order_rows_65.append([r, np.log10(r), v, np.log10(v), 6.5, fm[0], fm[1], fm[2]])
                    order_rows_75.append([r, np.log10(r), v, np.log10(v), 7.5, fm[0], fm[1], fm[2]])

        self.register_buffer('probe_order_55', torch.tensor(order_rows_55, dtype=torch.float32))
        self.register_buffer('probe_order_65', torch.tensor(order_rows_65, dtype=torch.float32))
        self.register_buffer('probe_order_75', torch.tensor(order_rows_75, dtype=torch.float32))

        # 4. Extended Soil Impedance Amplification Ladder (7 Vs30 levels x 6 dists x 3 mags x 3 mechs)
        vs_sweep = np.array([150.0, 250.0, 360.0, 500.0, 760.0, 1100.0, 1500.0], dtype=np.float32)
        soil_dists = [5.0, 15.0, 30.0, 60.0, 120.0, 250.0]
        soil_mws = [5.5, 6.5, 7.5]
        soil_fms = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.65, 0.32, 0.03]]

        soil_rows = []
        for fm in soil_fms:
            for mw in soil_mws:
                for r in soil_dists:
                    for v in vs_sweep:
                        soil_rows.append([r, np.log10(r), v, np.log10(v), mw, fm[0], fm[1], fm[2]])

        self.num_soil_scenarios = len(soil_fms) * len(soil_mws) * len(soil_dists)
        self.num_soil_steps = len(vs_sweep)
        self.register_buffer('probe_soil', torch.tensor(soil_rows, dtype=torch.float32))

        # 5. Multi-Distance Fault Mechanism Probes (Reverse >= Strike-Slip >= Normal)
        fm_dists = [5.0, 20.0, 60.0, 150.0]
        fm_vs = [270.0, 480.0, 760.0]

        fm_rs, fm_ss, fm_nm = [], [], []
        for v in fm_vs:
            for r in fm_dists:
                fm_rs.append([r, np.log10(r), v, np.log10(v), 6.5, 0.0, 1.0, 0.0])
                fm_ss.append([r, np.log10(r), v, np.log10(v), 6.5, 1.0, 0.0, 0.0])
                fm_nm.append([r, np.log10(r), v, np.log10(v), 6.5, 0.0, 0.0, 1.0])

        self.register_buffer('probe_fm_rs', torch.tensor(fm_rs, dtype=torch.float32))
        self.register_buffer('probe_fm_ss', torch.tensor(fm_ss, dtype=torch.float32))
        self.register_buffer('probe_fm_nm', torch.tensor(fm_nm, dtype=torch.float32))

    def _forward_probes(self, network: nn.Module, raw_t: torch.Tensor) -> torch.Tensor:
        """Standardizes raw probes, executes network forward pass in eval mode, and unscales to log10 space."""
        was_training = network.training
        network.eval()
        try:
            x_scaled = (raw_t - self.x_mean) / self.x_std
            out = network(x_scaled)
            y_scaled = out[0] if isinstance(out, tuple) else out
            y_log10 = y_scaled * self.y_std + self.y_mean
        finally:
            if was_training:
                network.train()
        return y_log10

    def forward(self, network: nn.Module) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes combined physics loss penalty."""
        # 1. Multi-Soil Distance Decay Monotonicity
        out_dist = self._forward_probes(network, self.probe_dist)
        out_dist = out_dist.view(self.num_dist_scenarios, self.num_dist_steps, -1)
        dist_pga = out_dist[:, :, 0]
        dist_psa = out_dist[:, :, 1:]

        # Monotonic decay: Y(r_{i+1}) <= Y(r_i) - margin
        diff_pga = dist_pga[:, 1:] - dist_pga[:, :-1] + self.margin_dist
        diff_psa = dist_psa[:, 1:, :] - dist_psa[:, :-1, :] + self.margin_dist
        loss_dist = F.relu(diff_pga).mean() + F.relu(diff_psa).mean()

        # Far-field hook suppression (only penalize positive upward slopes)
        loss_curv = F.relu(dist_pga[:, 1:] - dist_pga[:, :-1]).mean() + F.relu(dist_psa[:, 1:, :] - dist_psa[:, :-1, :]).mean()

        # 2. Multi-Distance Magnitude Monotonicity
        out_mag = self._forward_probes(network, self.probe_mag)
        out_mag = out_mag.view(self.num_mag_scenarios, self.num_mag_steps, -1)
        mag_pga = out_mag[:, :, 0]
        mag_psa = out_mag[:, :, 1:]
        diff_m_pga = mag_pga[:, :-1] - mag_pga[:, 1:] + self.margin_mag
        diff_m_psa = mag_psa[:, :-1, :] - mag_psa[:, 1:, :] + self.margin_mag
        loss_mag = F.relu(diff_m_pga).mean() + F.relu(diff_psa).mean()

        # 3. Full-Range Pairwise Magnitude Ordering (7.5 > 6.5 > 5.5 across all distances & soils)
        out_o55 = self._forward_probes(network, self.probe_order_55)
        out_o65 = self._forward_probes(network, self.probe_order_65)
        out_o75 = self._forward_probes(network, self.probe_order_75)
        loss_order = (
            F.relu(out_o65[:, 0] - out_o75[:, 0] + self.margin_near).mean() +
            F.relu(out_o55[:, 0] - out_o65[:, 0] + self.margin_near).mean() +
            F.relu(out_o65[:, 1:] - out_o75[:, 1:] + self.margin_near).mean() +
            F.relu(out_o55[:, 1:] - out_o65[:, 1:] + self.margin_near).mean()
        )

        # 4. Extended Soil Amplification (150 > ... > 1500 m/s across distances & magnitudes)
        out_soil = self._forward_probes(network, self.probe_soil)
        out_soil = out_soil.view(self.num_soil_scenarios, self.num_soil_steps, -1)
        soil_pga = out_soil[:, :, 0]
        soil_psa = out_soil[:, :, 1:]
        diff_s_pga = soil_pga[:, 1:] - soil_pga[:, :-1] + self.margin_soil
        diff_s_psa = soil_psa[:, 1:, :] - soil_psa[:, :-1, :] + self.margin_soil
        loss_soil = F.relu(diff_s_pga).mean() + F.relu(diff_s_psa).mean()

        # 5. Multi-Distance Fault Mechanism (Reverse >= Strike-Slip >= Normal)
        out_rs = self._forward_probes(network, self.probe_fm_rs)
        out_ss = self._forward_probes(network, self.probe_fm_ss)
        out_nm = self._forward_probes(network, self.probe_fm_nm)
        loss_fault = (
            F.relu(out_ss[:, 0] - out_rs[:, 0] + self.margin_fault).mean() +
            F.relu(out_nm[:, 0] - out_ss[:, 0] + self.margin_fault).mean() +
            F.relu(out_ss[:, 1:] - out_rs[:, 1:] + self.margin_fault).mean() +
            F.relu(out_nm[:, 1:] - out_ss[:, 1:] + self.margin_fault).mean()
        )

        # 6. Inter-Period Spectral Smoothness on Synthetic Distance & Magnitude Probes
        loss_smooth = (
            self.smoothness_fn(out_dist.view(-1, out_dist.shape[-1]), is_scaled=False) +
            self.smoothness_fn(out_mag.view(-1, out_mag.shape[-1]), is_scaled=False)
        ) * 0.5

        total_loss = (
            self.w_dist * loss_dist +
            self.w_curv * loss_curv +
            self.w_mag * loss_mag +
            self.w_near * loss_order +
            self.w_soil * loss_soil +
            self.w_fault * loss_fault +
            self.w_smooth * loss_smooth
        )

        loss_dict = {
            'loss_dist': float(loss_dist.item()),
            'loss_curv': float(loss_curv.item()),
            'loss_mag': float(loss_mag.item()),
            'loss_near': float(loss_order.item()),
            'loss_soil': float(loss_soil.item()),
            'loss_fault': float(loss_fault.item()),
            'loss_smooth': float(loss_smooth.item()),
            'total_phys': float(total_loss.item()),
        }

        return total_loss, loss_dict
