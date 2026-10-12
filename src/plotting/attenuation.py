import re
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# Default magnitude bins and colors matching reference style (others/attenuation_ref.jpeg)
MW_SCATTER_BINS = [
    {"label": r"Recorded (5 < $M_w \leq$ 6)", "lo": 5.0, "hi": 6.0, "color": "#6baed6"},
    {"label": r"Recorded (6 < $M_w \leq$ 7)", "lo": 6.0, "hi": 7.0, "color": "#fdae6b"},
    {"label": r"Recorded (7 < $M_w \leq$ 8)", "lo": 7.0, "hi": 8.0, "color": "#d94747"},
]

CURVE_SPECS = [
    {"mw": 5.5, "label": r"Predicted Median $M_w$ = 5.5", "color": "#1f4e79", "lw": 2.0, "m_lo": 5.0, "m_hi": 6.0},
    {"mw": 6.5, "label": r"Predicted Median $M_w$ = 6.5", "color": "#c05621", "lw": 2.2, "m_lo": 6.0, "m_hi": 7.0},
    {"mw": 7.5, "label": r"Predicted Median $M_w$ = 7.5", "color": "#8b1e1e", "lw": 2.2, "m_lo": 7.0, "m_hi": 8.0},
]

# Standard 3-bin site condition stratification
VS30_BINS = [
    {"title": r"$\mathbf{V_{s30} < 360\ m/s}$", "mask_fn": lambda df: df["Vs30"] < 360.0, "eval_vs30": 270.0},
    {"title": r"$\mathbf{360 < V_{s30} < 700\ m/s}$", "mask_fn": lambda df: (df["Vs30"] >= 360.0) & (df["Vs30"] <= 700.0), "eval_vs30": 480.0},
    {"title": r"$\mathbf{V_{s30} > 700\ m/s}$", "mask_fn": lambda df: df["Vs30"] > 700.0, "eval_vs30": 760.0},
]


def _resolve_fault_mechanism(
    fault_type: str,
    df_data: pd.DataFrame,
    mw_lo: float = 3.0,
    mw_hi: float = 9.0,
) -> Tuple[float, float, float]:
    """
    Resolves fault mechanism mixture weights [fault_SS, fault_RS, fault_NM].

    When fault_type is 'representative', 'auto', or 'dataset', computes the empirical
    record-level fault mechanism proportions from df_data within (mw_lo, mw_hi].
    This ensures parametric curves pass through the center of empirical scatter across
    all magnitude bins without mechanism mismatch.

    Otherwise, explicitly maps:
        'SS' -> (1.0, 0.0, 0.0)
        'RS' -> (0.0, 1.0, 0.0)
        'NM' -> (0.0, 0.0, 1.0)
    """
    ft = fault_type.lower() if fault_type is not None else "representative"
    if ft in ("representative", "auto", "dataset"):
        mw_col = "Mw" if "Mw" in df_data.columns else ("mag" if "mag" in df_data.columns else ("Earthquake Magnitude" if "Earthquake Magnitude" in df_data.columns else None))
        if mw_col is not None:
            m_mask = (df_data[mw_col] > mw_lo) & (df_data[mw_col] <= mw_hi)
            sub = df_data[m_mask] if m_mask.any() else df_data
        else:
            sub = df_data
        ss = float(sub["fault_SS"].mean()) if "fault_SS" in sub.columns else 0.0
        rs = float(sub["fault_RS"].mean()) if "fault_RS" in sub.columns else 0.0
        nm = float(sub["fault_NM"].mean()) if "fault_NM" in sub.columns else 0.0
        tot = ss + rs + nm
        if tot > 0:
            return ss / tot, rs / tot, nm / tot
        return 1.0, 0.0, 0.0
    elif ft == "ss":
        return 1.0, 0.0, 0.0
    elif ft == "rs":
        return 0.0, 1.0, 0.0
    elif ft == "nm":
        return 0.0, 0.0, 1.0
    else:
        raise ValueError(
            f"Unsupported fault_type '{fault_type}'. Supported: 'representative', 'SS', 'RS', 'NM'."
        )


def _is_tabnet(model: nn.Module) -> bool:
    if hasattr(model, "network") and hasattr(model.network, "tabnet"):
        return True
    if hasattr(model, "tabnet") or type(model).__name__ == "TabNetRegressor":
        return True
    return False


def _predict_synthetic_grid(
    model: nn.Module,
    feats: np.ndarray,
    norm_stats: Dict[str, torch.Tensor],
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates model on synthetic [N, 8] feature matrix using self-loop topology.
    Uses representative network edge attributes (e_mean) so edge MLPs receive
    zero-mean normalized inputs consistent with training and PINN calibration.
    """
    if device is None:
        target_mod = model.network if hasattr(model, 'network') else model
        try:
            device = next(target_mod.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_tabnet = _is_tabnet(model)

    if is_tabnet:
        net = model.network if hasattr(model, 'network') else model
        net.eval()
        net.to(device)

        def _to_t(val):
            if isinstance(val, torch.Tensor):
                return val.to(device)
            return torch.as_tensor(val, dtype=torch.float32, device=device)

        x_mean = _to_t(norm_stats['x_mean'])
        x_std = _to_t(norm_stats['x_std'])
        y_mean = _to_t(norm_stats['y_mean'])
        y_std = _to_t(norm_stats['y_std'])

        x_t = torch.tensor(feats, dtype=torch.float32, device=device)
        x_scaled = (x_t - x_mean) / x_std

        with torch.no_grad():
            out = net(x_scaled)
            out_scaled = out[0] if isinstance(out, tuple) else out
            out_unscaled = out_scaled * y_std + y_mean
            pga_log10 = out_unscaled[:, 0]
            psa_log10 = out_unscaled[:, 1:]

            psa_lin = (10.0 ** psa_log10).cpu().numpy()
            pga_lin = (10.0 ** pga_log10).cpu().numpy()

        return psa_lin, pga_lin

    model.eval()
    model = model.to(device)

    N = feats.shape[0]
    x = torch.tensor(feats, dtype=torch.float32, device=device)
    edge_index = torch.tensor([list(range(N)), list(range(N))], dtype=torch.long, device=device)

    # Use dataset mean edge attributes to represent realistic station network baseline
    if "e_mean" in norm_stats:
        ea = norm_stats["e_mean"].to(device).unsqueeze(0).expand(N, -1)
    else:
        ea = torch.zeros(N, 3, device=device)

    y_mean = norm_stats["y_mean"].to(device)
    y_std = norm_stats["y_std"].to(device)
    y_pga_mean = norm_stats["y_pga_mean"].to(device)
    y_pga_std = norm_stats["y_pga_std"].to(device)

    with torch.no_grad():
        out_psa, out_pga = model(x, edge_index, ea)
        psa_log = (out_psa * y_std) + y_mean
        pga_log = (out_pga.squeeze(-1) * y_pga_std) + y_pga_mean

        psa_lin = torch.exp(psa_log).cpu().numpy()
        pga_lin = torch.exp(pga_log).cpu().numpy()

    return psa_lin, pga_lin


def plot_attenuation_psa(
    model: nn.Module,
    df_data: pd.DataFrame,
    norm_stats: Dict[str, torch.Tensor],
    period_cols: List[str],
    target_periods: Optional[List[float]] = None,
    vs30_fixed: Optional[float] = None,
    fault_type: str = "representative",
    rjb_min: float = 10.0,
    rjb_max: float = 500.0,
    n_points: int = 100,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    df_curves: Optional[pd.DataFrame] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots site-stratified parametric attenuation curves (PSA vs Rjb) across spectral periods
    and Vs30 site classes, formatted to match reference seismological benchmarks (others/attenuation_ref.jpeg).

    Layout:
        Rows = Spectral Periods (e.g., T = 0.01s, 0.10s, 0.50s, 1.00s)
        Columns = Site Classes (Vs30 < 360 m/s, 360 < Vs30 < 700 m/s, Vs30 > 700 m/s)
    """
    if target_periods is None:
        target_periods = [0.01, 0.10, 0.50, 1.00]

    curve_df = df_curves if df_curves is not None else df_data

    n_rows = len(target_periods)
    n_cols = len(VS30_BINS)
    if figsize is None:
        figsize = (13, max(8, 3.4 * n_rows))

    # Parse period floats from column names (e.g. 'T0.010S' -> 0.010)
    period_floats = []
    for c in period_cols:
        m = re.search(r"(\d+\.?\d*)", str(c))
        period_floats.append(float(m.group(1)) if m else float(c))
    period_floats = np.array(period_floats)

    matched_indices = [np.argmin(np.abs(period_floats - tp)) for tp in target_periods]
    rjb_sweep = np.geomspace(rjb_min, rjb_max, n_points)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)

    for row_idx, (tp, p_idx) in enumerate(zip(target_periods, matched_indices)):
        col_name = period_cols[p_idx]
        act_p = period_floats[p_idx]

        for col_idx, v_info in enumerate(VS30_BINS):
            ax = axes[row_idx, col_idx]
            v_mask = v_info["mask_fn"](df_data)
            sub_v_curve = curve_df[v_info["mask_fn"](curve_df)]
            if vs30_fixed is not None:
                eval_vs30 = vs30_fixed
            elif len(sub_v_curve) > 0 and "Vs30" in sub_v_curve.columns and sub_v_curve["Vs30"].notna().any():
                eval_vs30 = float(sub_v_curve["Vs30"].median())
            else:
                eval_vs30 = v_info["eval_vs30"]

            # 1. Scatter recorded empirical data within this Vs30 site class binned by Mw
            for m_info in MW_SCATTER_BINS:
                m_mask = (
                    (df_data["Mw"] > m_info["lo"]) &
                    (df_data["Mw"] <= m_info["hi"]) &
                    v_mask &
                    (df_data[col_name] > 0)
                )
                sub = df_data[m_mask]
                ax.scatter(
                    sub["Rjb"], sub[col_name],
                    s=12,
                    facecolors="none",
                    edgecolors=m_info["color"],
                    linewidths=0.7,
                    alpha=0.55,
                    zorder=2,
                )

            # Resolve consistent reference fault mechanism for parametric curves
            ss_val, rs_val, nm_val = _resolve_fault_mechanism(fault_type, curve_df)
            log_fn = np.log10 if _is_tabnet(model) else np.log

            # 2. Plot model attenuation curves for this specific Vs30 condition
            for c_info in CURVE_SPECS:
                mw_val = c_info["mw"]
                x_syn = np.column_stack([
                    rjb_sweep,
                    log_fn(rjb_sweep),
                    np.full_like(rjb_sweep, eval_vs30),
                    np.full_like(rjb_sweep, log_fn(eval_vs30)),
                    np.full_like(rjb_sweep, mw_val),
                    np.full_like(rjb_sweep, ss_val),
                    np.full_like(rjb_sweep, rs_val),
                    np.full_like(rjb_sweep, nm_val),
                ])
                psa_lin, _ = _predict_synthetic_grid(model, x_syn, norm_stats)

                ax.plot(
                    rjb_sweep,
                    psa_lin[:, p_idx],
                    color=c_info["color"],
                    linewidth=c_info["lw"],
                    zorder=3,
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(rjb_min, rjb_max)
            ax.set_ylim(1e-6, 1e1)
            ax.grid(True, which="both", linestyle="-", linewidth=0.4, color="#e5e7eb")

            # Column title on top row
            if row_idx == 0:
                ax.set_title(v_info["title"], fontsize=12, pad=10)

            # Row label on leftmost column
            if col_idx == 0:
                ax.set_ylabel(f"T = {act_p:.2f} s", fontsize=11, fontweight="bold")

    # Common X and Y super-labels
    fig.text(0.5, 0.05, r"$\mathbf{Distance,\ R_{JB}\ (km)}$", ha="center", fontsize=13)
    fig.text(0.04, 0.52, r"$\mathbf{Intensity\ Measure\ (g)}$", va="center", rotation="vertical", fontsize=13)

    # Unified bottom legend matching reference layout
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#6baed6", markeredgewidth=1.0, markersize=7, label=r"Recorded (5 < $M_w \leq$ 6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d94747", markeredgewidth=1.0, markersize=7, label=r"Recorded (7 < $M_w \leq$ 8)"),
        Line2D([0], [0], color="#c05621", lw=2.2, label=r"Predicted Median $M_w$ = 6.5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#fdae6b", markeredgewidth=1.0, markersize=7, label=r"Recorded (6 < $M_w \leq$ 7)"),
        Line2D([0], [0], color="#1f4e79", lw=2.0, label=r"Predicted Median $M_w$ = 5.5"),
        Line2D([0], [0], color="#8b1e1e", lw=2.2, label=r"Predicted Median $M_w$ = 7.5"),
    ]

    fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=11)

    plt.subplots_adjust(left=0.10, right=0.97, top=0.96, bottom=0.09, hspace=0.10, wspace=0.08)
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_attenuation_pga(
    model: nn.Module,
    df_data: pd.DataFrame,
    norm_stats: Dict[str, torch.Tensor],
    vs30_fixed: Optional[float] = None,
    fault_type: str = "representative",
    rjb_min: float = 10.0,
    rjb_max: float = 500.0,
    n_points: int = 100,
    figsize: Tuple[int, int] = (13, 5.2),
    save_path: Optional[str] = None,
    df_curves: Optional[pd.DataFrame] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots site-stratified parametric attenuation curves for Peak Ground Acceleration (PGA vs Rjb)
    across the 3 standard Vs30 site classes matching reference style (others/attenuation_ref.jpeg).
    """
    curve_df = df_curves if df_curves is not None else df_data

    n_cols = len(VS30_BINS)
    rjb_sweep = np.geomspace(rjb_min, rjb_max, n_points)

    pga_col = "PGA (g)" if "PGA (g)" in df_data.columns else ("PGA" if "PGA" in df_data.columns else "pga_true")

    fig, axes = plt.subplots(1, n_cols, figsize=figsize, sharex=True, sharey=True)

    for col_idx, v_info in enumerate(VS30_BINS):
        ax = axes[col_idx]
        v_mask = v_info["mask_fn"](df_data)
        sub_v_curve = curve_df[v_info["mask_fn"](curve_df)]
        if vs30_fixed is not None:
            eval_vs30 = vs30_fixed
        elif len(sub_v_curve) > 0 and "Vs30" in sub_v_curve.columns and sub_v_curve["Vs30"].notna().any():
            eval_vs30 = float(sub_v_curve["Vs30"].median())
        else:
            eval_vs30 = v_info["eval_vs30"]

        # 1. Scatter recorded empirical data within this Vs30 site class
        for m_info in MW_SCATTER_BINS:
            m_mask = (
                (df_data["Mw"] > m_info["lo"]) &
                (df_data["Mw"] <= m_info["hi"]) &
                v_mask &
                (df_data[pga_col] > 0)
            )
            sub = df_data[m_mask]
            ax.scatter(
                sub["Rjb"], sub[pga_col],
                s=12,
                facecolors="none",
                edgecolors=m_info["color"],
                linewidths=0.7,
                alpha=0.55,
                zorder=2,
            )

        # Resolve consistent reference fault mechanism for parametric curves
        ss_val, rs_val, nm_val = _resolve_fault_mechanism(fault_type, curve_df)
        log_fn = np.log10 if _is_tabnet(model) else np.log

        # 2. Predicted parametric curves for standard magnitudes Mw = [5.5, 6.5, 7.5]
        for c_info in CURVE_SPECS:
            mw_val = c_info["mw"]
            x_syn = np.column_stack([
                rjb_sweep,
                log_fn(rjb_sweep),
                np.full_like(rjb_sweep, eval_vs30),
                np.full_like(rjb_sweep, log_fn(eval_vs30)),
                np.full_like(rjb_sweep, mw_val),
                np.full_like(rjb_sweep, ss_val),
                np.full_like(rjb_sweep, rs_val),
                np.full_like(rjb_sweep, nm_val),
            ])

            _, pga_lin = _predict_synthetic_grid(model, x_syn, norm_stats)
            ax.plot(
                rjb_sweep,
                pga_lin,
                color=c_info["color"],
                linewidth=c_info["lw"],
                zorder=3,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(rjb_min, rjb_max)
        ax.set_ylim(1e-6, 1e1)
        ax.grid(True, which="both", linestyle="-", linewidth=0.4, color="#e5e7eb")
        ax.set_title(v_info["title"], fontsize=12, pad=10)

        if col_idx == 0:
            ax.set_ylabel(r"$\mathbf{PGA\ (g)}$", fontsize=12)

    fig.text(0.5, 0.12, r"$\mathbf{Distance,\ R_{JB}\ (km)}$", ha="center", fontsize=12)

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#6baed6", markeredgewidth=1.0, markersize=7, label=r"Recorded (5 < $M_w \leq$ 6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#d94747", markeredgewidth=1.0, markersize=7, label=r"Recorded (7 < $M_w \leq$ 8)"),
        Line2D([0], [0], color="#c05621", lw=2.2, label=r"Predicted Median $M_w$ = 6.5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#fdae6b", markeredgewidth=1.0, markersize=7, label=r"Recorded (6 < $M_w \leq$ 7)"),
        Line2D([0], [0], color="#1f4e79", lw=2.0, label=r"Predicted Median $M_w$ = 5.5"),
        Line2D([0], [0], color="#8b1e1e", lw=2.2, label=r"Predicted Median $M_w$ = 7.5"),
    ]

    fig.legend(handles=legend_elements, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=10.5)

    plt.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.25, wspace=0.08)
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
