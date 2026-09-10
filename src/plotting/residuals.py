"""
Residual analysis plots for Seismic GNN.
Reference: Cell 20 & Cell 24 of others/gnn/GNN.ipynb.
"""

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


def plot_residuals_per_feature(
    df_residuals: pd.DataFrame,
    features: Optional[List[str]] = None,
    target_col: str = 'resid_pga',
    target_name: str = 'ln(PGA)',
    n_bins: int = 10,
    figsize: Tuple[int, int] = (15, 4.5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots residuals (ln(true) - ln(pred)) against physical predictors (Mw, Rjb, Vs30)
    with binned means and ±1σ error bars.
    """
    if features is None:
        features = ['Mw', 'Rjb', 'Vs30']

    fig, axes = plt.subplots(1, len(features), figsize=figsize)
    if len(features) == 1:
        axes = [axes]

    for ax, feat in zip(axes, features):
        x_vals = df_residuals[feat].values
        res_vals = df_residuals[target_col].values

        valid_mask = np.isfinite(x_vals) & np.isfinite(res_vals)
        x_vals = x_vals[valid_mask]
        res_vals = res_vals[valid_mask]
        if len(x_vals) == 0:
            continue

        # Scatter
        ax.scatter(x_vals, res_vals, color='#7f7f7f', alpha=0.35, s=12, label='Record')

        # Binning
        if feat in ['Rjb', 'Vs30']:
            # Log-spaced bins
            min_v = max(float(x_vals.min()), 0.01)
            max_v = max(float(x_vals.max()), min_v + 1e-4)
            bins = np.geomspace(min_v, max_v, n_bins + 1)
            ax.set_xscale('log')
        else:
            min_v = float(x_vals.min())
            max_v = max(float(x_vals.max()), min_v + 1e-4)
            bins = np.linspace(min_v, max_v, n_bins + 1)

        bin_centers = []
        bin_means = []
        bin_stds = []

        for b_idx in range(n_bins):
            if b_idx == n_bins - 1:
                mask = (x_vals >= bins[b_idx]) & (x_vals <= bins[b_idx + 1])
            else:
                mask = (x_vals >= bins[b_idx]) & (x_vals < bins[b_idx + 1])
            if mask.sum() >= 3:
                if feat in ['Rjb', 'Vs30']:
                    center = np.sqrt(bins[b_idx] * bins[b_idx + 1])
                else:
                    center = 0.5 * (bins[b_idx] + bins[b_idx + 1])
                bin_centers.append(center)
                bin_means.append(np.mean(res_vals[mask]))
                bin_stds.append(np.std(res_vals[mask]))

        if bin_centers:
            ax.errorbar(
                bin_centers,
                bin_means,
                yerr=bin_stds,
                fmt='s-',
                color='#e41a1c',
                linewidth=1.8,
                markersize=6,
                capsize=4,
                label='Binned Mean ± 1σ',
                zorder=5,
            )

        ax.axhline(0.0, color='black', linestyle='--', linewidth=1.2, alpha=0.8)
        ax.set_title(f"Residual {target_name} vs {feat}", fontweight='bold', fontsize=11)
        ax.set_xlabel(f"{feat}", fontsize=11)
        ax.set_ylabel(f"Residual {target_name}", fontsize=11)
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig


def plot_residuals_distribution(
    residuals: np.ndarray,
    target_name: str = "ln(PGA)",
    figsize: Tuple[int, int] = (7, 5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots histogram of residuals fitted with a Gaussian normal distribution.
    """
    res = residuals.flatten()
    res = res[np.isfinite(res)]

    fig, ax = plt.subplots(figsize=figsize)
    if len(res) == 0:
        ax.set_title(f"Residual Distribution — {target_name} (No valid data)", fontweight='bold', fontsize=12)
        return fig

    mu = float(np.mean(res))
    sigma = float(np.std(res))

    count, bins, _ = ax.hist(res, bins=min(40, max(5, len(res) // 5)), density=True, alpha=0.6, color='#2b83ba', edgecolor='black', label='Empirical Residuals')

    # Gaussian PDF
    if sigma > 1e-6:
        x_pdf = np.linspace(bins.min(), bins.max(), 200)
        y_pdf = norm.pdf(x_pdf, mu, sigma)
        ax.plot(x_pdf, y_pdf, 'r-', linewidth=2.2, label=f'Gaussian Fit\n(μ={mu:+.3f}, σ={sigma:.3f})')
    else:
        ax.axvline(mu, color='r', linestyle='-', linewidth=2.0, label=f'Mean (μ={mu:+.3f})')

    ax.axvline(0.0, color='black', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.set_title(f"Residual Distribution — {target_name}", fontweight='bold', fontsize=12)
    ax.set_xlabel(f"Residual ({target_name})", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
