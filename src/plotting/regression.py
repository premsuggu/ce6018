"""
Observed vs. Predicted regression plots for PSA and PGA.
Reference: Cell 16 & Cell 17 of others/gnn/GNN.ipynb.
"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def plot_regression_scatter(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    title: str = "Pseudo-Spectral Acceleration (PSA)",
    xlabel: str = "Observed ln(PSA)",
    ylabel: str = "Predicted ln(PSA)",
    is_log: bool = True,
    figsize: Tuple[int, int] = (7, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots predicted vs observed values with 1:1 line and performance metrics.
    """
    y_t = y_true_log.flatten()
    y_p = y_pred_log.flatten()

    mask = np.isfinite(y_t) & np.isfinite(y_p)
    y_t = y_t[mask]
    y_p = y_p[mask]

    fig, ax = plt.subplots(figsize=figsize)
    if len(y_t) == 0:
        ax.set_title(f"{title} (No valid data)", fontweight='bold', fontsize=12)
        return fig

    r2 = r2_score(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    bias = np.mean(y_t - y_p)

    # Scatter
    ax.scatter(y_t, y_p, color='#1f78b4', alpha=0.3, s=10, edgecolors='none')

    # 1:1 line
    min_val = min(y_t.min(), y_p.min())
    max_val = max(y_t.max(), y_p.max())
    padding = 0.05 * (max_val - min_val)
    lims = [min_val - padding, max_val + padding]

    ax.plot(lims, lims, 'r--', linewidth=2.0, label='1:1 Ideal Line')

    # Factor of 2 / 1-sigma bounds if in log space
    if is_log:
        ax.plot(lims, [lims[0] + rmse, lims[1] + rmse], 'k:', alpha=0.6, label='±1σ Bounds')
        ax.plot(lims, [lims[0] - rmse, lims[1] - rmse], 'k:', alpha=0.6)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)

    # Annotation box
    textstr = f"R² = {r2:.4f}\nRMSE = {rmse:.4f}\nBias = {bias:+.4f}\nN = {len(y_t):,}"
    props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85, edgecolor='#cccccc')
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)

    ax.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
