"""
Per-period performance curves (R², RMSE, Bias) across spectral periods.
Reference: Cell 25 of others/gnn/GNN.ipynb.
"""

import re
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_per_period_performance(
    df_metrics: pd.DataFrame,
    figsize: Tuple[int, int] = (15, 4.5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots R², RMSE, and Bias as functions of spectral period.
    """
    period_floats = []
    for c in df_metrics['period']:
        m = re.search(r"(\d+\.?\d*)", str(c))
        val = float(m.group(1)) if m else float(c)
        period_floats.append(val)
    periods = np.array(period_floats)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # 1. R² vs Period
    ax = axes[0]
    ax.plot(periods, df_metrics['R2'], 'o-', color='#2b83ba', markersize=3, linewidth=2.0)
    ax.set_xscale('log')
    ax.set_title("Coefficient of Determination (R²) vs. Period", fontweight='bold', fontsize=11)
    ax.set_xlabel("Period T (s)", fontsize=10)
    ax.set_ylabel("R² Score", fontsize=10)
    ax.set_ylim(-0.1, 1.0)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)

    # 2. RMSE vs Period
    ax = axes[1]
    ax.plot(periods, df_metrics['RMSE'], 's-', color='#d7191c', markersize=3, linewidth=2.0)
    ax.set_xscale('log')
    ax.set_title("RMSE vs. Period", fontweight='bold', fontsize=11)
    ax.set_xlabel("Period T (s)", fontsize=10)
    ax.set_ylabel("RMSE (Log Space)", fontsize=10)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)

    # 3. Bias vs Period
    ax = axes[2]
    ax.plot(periods, df_metrics['Bias'], '^-', color='#4daf4a', markersize=3, linewidth=2.0)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.set_xscale('log')
    ax.set_title("Mean Bias vs. Period", fontweight='bold', fontsize=11)
    ax.set_xlabel("Period T (s)", fontsize=10)
    ax.set_ylabel("Bias (ln(true) - ln(pred))", fontsize=10)
    ax.set_ylim(-0.5, 0.5)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
