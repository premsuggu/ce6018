"""
Response spectra and sensitivity analysis plots (PSA vs Period) for Seismic GNN.
Reference: Cell 13 of others/gnn/GNN.ipynb.
"""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import savgol_filter

from .attenuation import _predict_synthetic_grid


def _parse_period_seconds(period_cols: List[str]) -> np.ndarray:
    secs = []
    for c in period_cols:
        val = float(c.replace('T', '').replace('S', ''))
        secs.append(val)
    return np.array(secs)


def plot_sensitivity_spectra(
    model: nn.Module,
    norm_stats: Dict[str, torch.Tensor],
    period_cols: List[str],
    smooth: bool = True,
    figsize: Tuple[int, int] = (15, 11),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generates a 4-panel sensitivity study (PSA vs Period):
    (a) Varying Magnitude (Mw)
    (b) Varying Distance (Rjb)
    (c) Varying Site Condition (Vs30)
    (d) Varying Fault Mechanism (Reverse, Strike-Slip, Normal)
    """
    periods_sec = _parse_period_seconds(period_cols)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    def run_eval(feats: np.ndarray) -> np.ndarray:
        psa_lin, _ = _predict_synthetic_grid(model, feats, norm_stats)
        if smooth and psa_lin.shape[1] >= 15:
            # Apply Savitzky-Golay smoothing on log spectrum
            smoothed = np.zeros_like(psa_lin)
            for i in range(len(psa_lin)):
                log_p = np.log(psa_lin[i] + 1e-12)
                window = min(25, (len(log_p) // 2) * 2 - 1)
                if window > 3:
                    smoothed[i] = np.exp(savgol_filter(log_p, window_length=window, polyorder=2))
                else:
                    smoothed[i] = psa_lin[i]
            return smoothed
        return psa_lin

    # --- Panel (a): Varying Magnitude (Rjb=20 km, Vs30=760 m/s, SS) ---
    ax = axes[0]
    mw_list = [5.0, 6.0, 6.8, 7.6]
    mw_colors = ["#2b83ba", "#abdda4", "#fdae61", "#d7191c"]
    feats_a = []
    for mw in mw_list:
        feats_a.append([20.0, np.log(20.0), 760.0, np.log(760.0), mw, 1.0, 0.0, 0.0])
    psa_a = run_eval(np.array(feats_a, dtype=np.float32))
    for i, (mw, col) in enumerate(zip(mw_list, mw_colors)):
        ax.plot(periods_sec, psa_a[i], color=col, linewidth=2.2, label=f"Mw = {mw:.1f}")
    ax.set_title("(a) Magnitude Scaling (Rjb=20 km, Vs30=760 m/s)", fontweight='bold', fontsize=12)
    ax.set_xlabel("Period T (s)", fontsize=11)
    ax.set_ylabel("PSA (g)", fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(fontsize=10)

    # --- Panel (b): Varying Distance (Mw=6.5, Vs30=760 m/s, SS) ---
    ax = axes[1]
    rjb_list = [5.0, 20.0, 50.0, 120.0]
    rjb_colors = ["#7b3294", "#c2a5cf", "#a6dba0", "#008837"]
    feats_b = []
    for r in rjb_list:
        feats_b.append([r, np.log(r), 760.0, np.log(760.0), 6.5, 1.0, 0.0, 0.0])
    psa_b = run_eval(np.array(feats_b, dtype=np.float32))
    for i, (r, col) in enumerate(zip(rjb_list, rjb_colors)):
        ax.plot(periods_sec, psa_b[i], color=col, linewidth=2.2, label=f"Rjb = {r:.0f} km")
    ax.set_title("(b) Distance Decay (Mw=6.5, Vs30=760 m/s)", fontweight='bold', fontsize=12)
    ax.set_xlabel("Period T (s)", fontsize=11)
    ax.set_ylabel("PSA (g)", fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(fontsize=10)

    # --- Panel (c): Varying Site Class / Vs30 (Mw=6.5, Rjb=20 km, SS) ---
    ax = axes[2]
    vs_list = [150.0, 360.0, 760.0, 1100.0]
    vs_labels = ["150 m/s (Soil E)", "360 m/s (Soil C/D)", "760 m/s (Rock B/C)", "1100 m/s (Hard Rock B)"]
    vs_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    feats_c = []
    for v in vs_list:
        feats_c.append([20.0, np.log(20.0), v, np.log(v), 6.5, 1.0, 0.0, 0.0])
    psa_c = run_eval(np.array(feats_c, dtype=np.float32))
    for i, (v_lbl, col) in enumerate(zip(vs_labels, vs_colors)):
        ax.plot(periods_sec, psa_c[i], color=col, linewidth=2.2, label=v_lbl)
    ax.set_title("(c) Site Amplification (Mw=6.5, Rjb=20 km)", fontweight='bold', fontsize=12)
    ax.set_xlabel("Period T (s)", fontsize=11)
    ax.set_ylabel("PSA (g)", fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(fontsize=10)

    # --- Panel (d): Varying Fault Mechanism (Mw=6.5, Rjb=20 km, Vs30=760 m/s) ---
    ax = axes[3]
    mechs = [
        ("Reverse (RS)", [0.0, 1.0, 0.0], "#e41a1c"),
        ("Strike-Slip (SS)", [1.0, 0.0, 0.0], "#377eb8"),
        ("Normal (NM)", [0.0, 0.0, 1.0], "#4daf4a"),
    ]
    feats_d = []
    for _, (ss, rs, nm), _ in mechs:
        feats_d.append([20.0, np.log(20.0), 760.0, np.log(760.0), 6.5, ss, rs, nm])
    psa_d = run_eval(np.array(feats_d, dtype=np.float32))
    for i, (lbl, _, col) in enumerate(mechs):
        ax.plot(periods_sec, psa_d[i], color=col, linewidth=2.2, label=lbl)
    ax.set_title("(d) Fault Mechanism (Mw=6.5, Rjb=20 km, Vs30=760 m/s)", fontweight='bold', fontsize=12)
    ax.set_xlabel("Period T (s)", fontsize=11)
    ax.set_ylabel("PSA (g)", fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig


def plot_response_spectra_samples(
    model: nn.Module,
    test_graphs: List,
    norm_stats: Dict[str, torch.Tensor],
    period_cols: List[str],
    n_samples: int = 4,
    figsize: Tuple[int, int] = (14, 9),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots observed vs predicted response spectra for individual sample stations from test set.
    """
    periods_sec = _parse_period_seconds(period_cols)
    y_mean = norm_stats['y_mean'].cpu().numpy()
    y_std = norm_stats['y_std'].cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    model.eval()
    sample_indices = np.linspace(0, len(test_graphs) - 1, n_samples, dtype=int)

    with torch.no_grad():
        for ax_idx, g_idx in enumerate(sample_indices):
            ax = axes[ax_idx]
            graph = test_graphs[g_idx]
            device = next(model.parameters()).device
            gx = graph.x.to(device)
            gei = graph.edge_index.to(device)
            gea = graph.edge_attr.to(device)

            out_psa, _ = model(gx, gei, gea)
            pred_log = (out_psa.cpu().numpy() * y_std) + y_mean
            true_log = graph.y_psa.cpu().numpy()

            # Plot first station of the graph
            st_idx = 0
            pred_psa = np.exp(pred_log[st_idx])
            true_psa = np.exp(true_log[st_idx])

            mw = graph.x[st_idx, 4].item()
            rjb = graph.x[st_idx, 0].item()
            vs30 = graph.x[st_idx, 2].item()

            ax.plot(periods_sec, true_psa, 'o-', color='#377eb8', markersize=3, label='Recorded (RotD50)', alpha=0.8)
            ax.plot(periods_sec, pred_psa, '-', color='#e41a1c', linewidth=2.2, label='SeismicGNN Predicted')

            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_title(f"Event {graph.eq_id} | Mw={mw:.2f}, Rjb={rjb:.1f} km, Vs30={vs30:.0f} m/s", fontsize=11, fontweight='bold')
            ax.set_xlabel("Period T (s)", fontsize=10)
            ax.set_ylabel("PSA (g)", fontsize=10)
            ax.grid(True, which='both', linestyle='--', alpha=0.4)
            if ax_idx == 0:
                ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
