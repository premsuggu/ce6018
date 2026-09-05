"""
3-Component standard deviation decomposition plots for Seismic GNN.
Reference: Cell 21 of others/gnn/GNN.ipynb.
"""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_sigma_decomposition(
    df_sigma: pd.DataFrame,
    period_cols: List[str],
    pga_sigma: Optional[Dict[str, float]] = None,
    figsize: Tuple[int, int] = (9, 5.5),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots the 3-component standard deviation decomposition across natural periods:
    - Total Sigma: sigma_tot = sqrt(tau^2 + phi^2)
    - Intra-Event Variability: phi (within-event residuals)
    - Inter-Event Variability: tau (between-event residuals)
    """
    period_floats = []
    for c in period_cols:
        val = float(c.replace('T', '').replace('S', ''))
        period_floats.append(val)
    periods = np.array(period_floats[:len(df_sigma)])

    tau = df_sigma['tau'].values
    phi = df_sigma['phi'].values
    sigma_tot = df_sigma['sigma_tot'].values

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(periods, sigma_tot, 'o-', color='#e41a1c', linewidth=2.2, markersize=4, label=r'Total Standard Deviation ($\sigma_{\mathrm{tot}}$)')
    ax.plot(periods, phi, 's--', color='#377eb8', linewidth=2.0, markersize=4, label=r'Intra-Event Variability ($\phi$)')
    ax.plot(periods, tau, '^:', color='#4daf4a', linewidth=2.0, markersize=4, label=r'Inter-Event Variability ($\tau$)')

    # If PGA sigma is provided, plot markers at T=0.01s
    if pga_sigma:
        t_pga = periods[0]
        ax.scatter([t_pga], [pga_sigma['sigma_tot_pga']], color='#e41a1c', marker='*', s=120, zorder=5)
        ax.scatter([t_pga], [pga_sigma['phi_pga']], color='#377eb8', marker='*', s=120, zorder=5)
        ax.scatter([t_pga], [pga_sigma['tau_pga']], color='#4daf4a', marker='*', s=120, zorder=5)

    ax.set_xscale('log')
    ax.set_title("3-Component Sigma Decomposition vs. Spectral Period", fontweight='bold', fontsize=12)
    ax.set_xlabel("Natural Period T (s)", fontsize=11)
    ax.set_ylabel("Standard Deviation (Log Units)", fontsize=11)
    ax.set_ylim(0.0, max(sigma_tot.max() * 1.25, 1.0))
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(loc='lower left', fontsize=10, framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
