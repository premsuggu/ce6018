"""
Geographic spatial distribution plots for earthquakes and recording stations.
Reference: Cell 29 of others/gnn/GNN.ipynb.
"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_earthquake_map(
    df_clean: pd.DataFrame,
    figsize: Tuple[int, int] = (10, 7),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plots the spatial distribution of earthquake recording stations and event epicenters.
    """
    fig, ax = plt.subplots(figsize=figsize)

    lat_col = 'Station_Lat' if 'Station_Lat' in df_clean.columns else 'Station Latitude'
    lon_col = 'Station_Lon' if 'Station_Lon' in df_clean.columns else 'Station Longitude'
    mw_col = 'Mw' if 'Mw' in df_clean.columns else 'Earthquake Magnitude'

    # Stations scatter
    scatter = ax.scatter(
        df_clean[lon_col],
        df_clean[lat_col],
        c=df_clean[mw_col],
        cmap='viridis',
        s=16,
        alpha=0.6,
        edgecolors='none',
    )

    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Earthquake Magnitude (Mw)", fontsize=11)

    ax.set_title("Geographic Distribution of Seismic Stations & Events", fontweight='bold', fontsize=12)
    ax.set_xlabel("Longitude (°)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
