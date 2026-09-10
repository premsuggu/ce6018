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
    def _find_col(candidates):
        for c in candidates:
            if c in df_clean.columns:
                return c
        return None

    lat_col = _find_col(['Station_Lat', 'Station Latitude', 'Latitude', 'Lat'])
    lon_col = _find_col(['Station_Lon', 'Station Longitude', 'Longitude', 'Lon'])
    mw_col = _find_col(['Mw', 'Earthquake Magnitude', 'Magnitude', 'M'])

    if lat_col is None or lon_col is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Station spatial coordinates (Lat/Lon) not present in dataset",
                ha='center', va='center', transform=ax.transAxes, fontsize=12, color='gray')
        ax.set_title("Geographic Distribution of Seismic Stations & Events", fontweight='bold', fontsize=12)
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        return fig

    fig, ax = plt.subplots(figsize=figsize)

    # Stations scatter
    if mw_col is not None:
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
    else:
        ax.scatter(
            df_clean[lon_col],
            df_clean[lat_col],
            color='#1f78b4',
            s=16,
            alpha=0.6,
            edgecolors='none',
        )

    ax.set_title("Geographic Distribution of Seismic Stations & Events", fontweight='bold', fontsize=12)
    ax.set_xlabel("Longitude (°)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig
