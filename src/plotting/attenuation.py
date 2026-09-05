"""
Attenuation curves and parametric distance-decay plots for Seismic GNN.
Reference: Cell 14 & Cell 15 of others/gnn/GNN.ipynb.
"""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


MW_BINS = [(4.0, 5.0), (5.0, 6.0), (6.0, 7.0), (7.0, 8.0)]
MW_COLORS = ["#58A6D6", "#F0B44C", "#38B48B", "#D58AB7"]
CURVE_MW = [4.5, 5.5, 6.5, 7.5]
CURVE_COLORS = ["#262626", "#E66101", "#4DAF4A", "#CC79A7"]


def _predict_synthetic_grid(
    model: nn.Module,
    feats: np.ndarray,
    norm_stats: Dict[str, torch.Tensor],
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates model on synthetic [N, 8] feature matrix using self-loop topology.
    Returns:
        psa_linear: [N, num_periods]
        pga_linear: [N, 1]
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    model = model.to(device)

    N = feats.shape[0]
    x = torch.tensor(feats, dtype=torch.float32, device=device)
    edge_index = torch.tensor([list(range(N)), list(range(N))], dtype=torch.long, device=device)
    ea = torch.zeros(N, 3, device=device)

    y_mean = norm_stats['y_mean'].to(device)
    y_std = norm_stats['y_std'].to(device)
    y_pga_mean = norm_stats['y_pga_mean'].to(device)
    y_pga_std = norm_stats['y_pga_std'].to(device)

    with torch.no_grad():
        out_psa, out_pga = model(x, edge_index, ea)
        psa_log = (out_psa * y_std) + y_mean
        pga_log = (out_pga * y_pga_std) + y_pga_mean

        psa_lin = torch.exp(psa_log).cpu().numpy()
        pga_lin = torch.exp(pga_log).cpu().numpy()

    return psa_lin, pga_lin


def plot_attenuation_psa(
    model: nn.Module,
    df_data: pd.DataFrame,
    norm_stats: Dict[str, torch.Tensor],
    period_cols: List[str],
    target_periods: Optional[List[float]] = None,
    vs30_fixed: float = 760.0,
    fault_type: str = 'SS',
    rjb_min: float = 0.1,
    rjb_max: float = 300.0,
    n_points: int = 100,
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots parametric attenuation curves (PSA vs Rjb) for selected spectral periods
    with empirical data scatter binned by magnitude.
    """
    if target_periods is None:
        target_periods = [0.01, 0.2, 1.0, 3.0]

    # Map target periods to closest available period columns
    period_floats = []
    for c in period_cols:
        val = float(c.replace('T', '').replace('S', ''))
        period_floats.append(val)
    period_floats = np.array(period_floats)

    matched_indices = []
    for tp in target_periods:
        idx = np.argmin(np.abs(period_floats - tp))
        matched_indices.append(idx)

    rjb_sweep = np.geomspace(rjb_min, rjb_max, n_points)
    ss_val = 1.0 if fault_type == 'SS' else 0.0
    rs_val = 1.0 if fault_type == 'RS' else 0.0
    nm_val = 1.0 if fault_type == 'NM' else 0.0

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    for ax_idx, (tp, p_idx) in enumerate(zip(target_periods, matched_indices)):
        ax = axes[ax_idx]
        col_name = period_cols[p_idx]
        act_p = period_floats[p_idx]

        # 1. Plot empirical data scatter binned by magnitude
        for (mw_lo, mw_hi), color in zip(MW_BINS, MW_COLORS):
            mask = (
                (df_data['Mw'] >= mw_lo) &
                (df_data['Mw'] < mw_hi) &
                (df_data['Rjb'] <= rjb_max) &
                (df_data[col_name] > 0)
            )
            ax.scatter(
                df_data.loc[mask, 'Rjb'],
                df_data.loc[mask, col_name],
                color=color,
                alpha=0.35,
                s=12,
                label=f"{mw_lo:.0f} ≤ Mw < {mw_hi:.0f}",
            )

        # 2. Plot model attenuation curves for discrete Mw values
        for mw_val, c_color in zip(CURVE_MW, CURVE_COLORS):
            feats = []
            for r in rjb_sweep:
                r_clamped = max(r, 0.01)
                feats.append([
                    r_clamped, np.log(r_clamped),
                    vs30_fixed, np.log(vs30_fixed),
                    mw_val, ss_val, rs_val, nm_val
                ])
            feats = np.array(feats, dtype=np.float32)
            psa_lin, _ = _predict_synthetic_grid(model, feats, norm_stats)

            ax.plot(
                rjb_sweep,
                psa_lin[:, p_idx],
                color=c_color,
                linewidth=2.2,
                label=f"Mw {mw_val:.1f}",
            )

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(rjb_min, rjb_max)
        ax.set_title(f"T = {act_p:.3f}s (Vs30 = {vs30_fixed:.0f} m/s, {fault_type})", fontweight='bold', fontsize=12)
        ax.set_xlabel("Joyner-Boore Distance Rjb (km)", fontsize=11)
        ax.set_ylabel("PSA (g)", fontsize=11)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)

        if ax_idx == 0:
            # Consolidate legend
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc='lower left', fontsize=9, framealpha=0.85)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig


def plot_attenuation_pga(
    model: nn.Module,
    df_data: pd.DataFrame,
    norm_stats: Dict[str, torch.Tensor],
    vs30_fixed: float = 760.0,
    fault_type: str = 'SS',
    rjb_min: float = 0.1,
    rjb_max: float = 300.0,
    n_points: int = 100,
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots parametric attenuation curves (PGA vs Rjb) across magnitudes
    with empirical data scatter.
    """
    rjb_sweep = np.geomspace(rjb_min, rjb_max, n_points)
    ss_val = 1.0 if fault_type == 'SS' else 0.0
    rs_val = 1.0 if fault_type == 'RS' else 0.0
    nm_val = 1.0 if fault_type == 'NM' else 0.0

    fig, ax = plt.subplots(figsize=figsize)

    # 1. Empirical data scatter
    pga_col = 'PGA (g)' if 'PGA (g)' in df_data.columns else 'pga_true'
    for (mw_lo, mw_hi), color in zip(MW_BINS, MW_COLORS):
        mask = (
            (df_data['Mw'] >= mw_lo) &
            (df_data['Mw'] < mw_hi) &
            (df_data['Rjb'] <= rjb_max) &
            (df_data[pga_col] > 0)
        )
        ax.scatter(
            df_data.loc[mask, 'Rjb'],
            df_data.loc[mask, pga_col],
            color=color,
            alpha=0.35,
            s=14,
            label=f"{mw_lo:.0f} ≤ Mw < {mw_hi:.0f}",
        )

    # 2. Predicted curves
    for mw_val, c_color in zip(CURVE_MW, CURVE_COLORS):
        feats = []
        for r in rjb_sweep:
            r_clamped = max(r, 0.01)
            feats.append([
                r_clamped, np.log(r_clamped),
                vs30_fixed, np.log(vs30_fixed),
                mw_val, ss_val, rs_val, nm_val
            ])
        feats = np.array(feats, dtype=np.float32)
        _, pga_lin = _predict_synthetic_grid(model, feats, norm_stats)

        ax.plot(
            rjb_sweep,
            pga_lin[:, 0],
            color=c_color,
            linewidth=2.2,
            label=f"Mw {mw_val:.1f}",
        )

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(rjb_min, rjb_max)
    ax.set_title(f"PGA Attenuation (Vs30 = {vs30_fixed:.0f} m/s, {fault_type})", fontweight='bold', fontsize=13)
    ax.set_xlabel("Joyner-Boore Distance Rjb (km)", fontsize=12)
    ax.set_ylabel("PGA (g)", fontsize=12)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='lower left', fontsize=10, framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
