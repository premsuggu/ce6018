import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

COL = ["#d62728", "#2ca02c", "#1f77b4", "#111111", "#9467bd", "#8c564b", "#e377c2"]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.linewidth": 1.2,
})

def lims(vals, positive=False, q=(0.01, 0.99), pad=0.06):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if positive: v = v[v > 0]
    if v.size == 0: return (1e-5, 1.0)
    
    # Clip values to avoid overflows in divisions or log scales
    if positive:
        v = np.clip(v, 1e-12, 1e10)
        
    lo, hi = np.quantile(v, q)
    if positive:
        # Avoid division by very small lo
        safe_lo = max(lo, 1e-12)
        factor = (hi / safe_lo) ** pad
        # Ensure factor is finite and reasonable
        if not np.isfinite(factor): factor = 1.1
        factor = max(factor, 1.05)
        
        return max(lo / factor, 1e-12), min(hi * factor, 1e12)
    else:
        span = hi - lo
        if not np.isfinite(span): span = 1.0
        return lo - pad * span, hi + pad * span

def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def cap(ax, text, i, wrap=44):
    import textwrap
    ax.set_title("")
    s = f"({chr(97+i)}) {text}"
    if len(s) > wrap:
        s = textwrap.fill(s, wrap)
    ax.set_xlabel((ax.get_xlabel() + "\n\n" if ax.get_xlabel() else "") + s, linespacing=1.2)

# --- 1. Parametric & Spectral ---
def param_panel(sets, periods, label, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes = axes.ravel()
    for i, (ax, (curves, title)) in enumerate(zip(axes, sets)):
        y_all = []
        for j, (lab, p, y) in enumerate(curves):
            yy = np.where(np.isfinite(y) & (y > 0), y, np.nan)
            y_all.append(yy)
            ax.loglog(p, yy, linewidth=2.2, color=COL[j % len(COL)], label=lab)
        ax.set_xlim(float(np.nanmin(periods)), float(np.nanmax(periods)))
        if y_all:
            ax.set_ylim(*lims(np.concatenate([v[np.isfinite(v)] for v in y_all if np.any(np.isfinite(v))]), positive=True, q=(0, 1)))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white", fontsize=9)
        cap(ax, title, i, wrap=50)
    fig.suptitle(f"{label} Parametric Spectra", fontsize=16, fontweight="bold")
    fig.supxlabel("Period (s, log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("PSA (g)", fontsize=14, fontweight="bold")
    save(fig, path)

def spectral(ev, periods, title, offset, path):
    yt, yp = 10 ** ev["y_true_log"][:, offset:], 10 ** ev["y_pred_log"][:, offset:]
    mt, mp = np.nanmedian(yt, axis=0), np.nanmedian(yp, axis=0)
    p10, p90 = np.nanpercentile(yp, 10, axis=0), np.nanpercentile(yp, 90, axis=0)
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    ax.loglog(periods, mt, color="#222222", linewidth=2.2, label="Observed median")
    ax.loglog(periods, mp, color="#0072B2", linewidth=2.2, label="Predicted median")
    ax.fill_between(periods, p10, p90, color="#0072B2", alpha=0.15, label="Predicted P10-P90")
    ax.set_xlim(float(np.nanmin(periods)), float(np.nanmax(periods)))
    ax.set_ylim(*lims(np.r_[mt, mp, p10, p90], positive=True))
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("SA (g)")
    ax.set_title(title, pad=10)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white")
    save(fig, path)

# --- 2. EDA & Evaluation ---
def hist(ax, x, title, xlabel, log=False, color="#4C78A8"):
    x = x[np.isfinite(x)]
    if len(x) == 0: return
    if log: x = x[x > 0]
    l = lims(x, positive=log)
    if log: ax.set_xscale("log")
    ax.hist(x, bins=24, color=color, alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(alpha=0.2)

def bar(ax, s, title, xlabel):
    counts = s.astype(str).replace("nan", np.nan).dropna().value_counts().sort_index()
    if counts.empty: return
    ax.bar(counts.index.astype(str), counts.values, color="#6B7280", alpha=0.85, edgecolor="white")
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=15)

def eda_panel(df_eda, name, path):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    ax = ax.ravel()
    hist(ax[0], df_eda["Magnitude_for_EDA"], f"{name}: Magnitude", "Mw", False, "#0072B2")
    hist(ax[1], df_eda["Rjb_for_EDA"], f"{name}: Distance", "RJB (km)", True, "#E69F00")
    hist(ax[2], df_eda["Depth_for_EDA"], f"{name}: Depth", "Depth (km)", False, "#009E73")
    hist(ax[3], df_eda["Vs30_for_EDA"], f"{name}: Vs30", "Vs30 (m/s)", True, "#CC79A7")
    bar(ax[4], df_eda["NEHRP_Class"], f"{name}: Site class", "Site class")
    bar(ax[5], df_eda["Mechanism_Class"], f"{name}: Mechanism", "Mechanism class")
    for i, a in enumerate(ax):
        a.set_xlabel("")
        a.set_ylabel("")
        cap(a, ["Magnitude", "Distance", "Depth", "Vs30", "Site class", "Mechanism"][i], i)
    fig.suptitle(f"{name} - EDA distributions", fontsize=16, fontweight="bold")
    fig.supxlabel("Value / category", fontsize=14, fontweight="bold")
    fig.supylabel("Count", fontsize=14, fontweight="bold")
    save(fig, path)

def mr_scatter(df_eda, name, path):
    fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
    pal = {
        "Strike Slip": "#2ca02c",
        "Normal": "#d62728",
        "Reverse": "#ff7f0e",
        "Normal-Oblique": "#1f77b4",
        "Reverse-Oblique": "#ffbb78",
    }
    for g, sub in df_eda.groupby("Mechanism_Class"):
        if g not in pal: continue
        ax.scatter(sub["Rjb_for_EDA"], sub["Magnitude_for_EDA"], s=25, alpha=0.7,
                  label=g, color=pal[g], edgecolors="none")
    ax.set_xscale("log")
    ax.set_xlim(*lims(df_eda["Rjb_for_EDA"], positive=True))
    ax.set_ylim(*lims(df_eda["Magnitude_for_EDA"], q=(0, 1)))
    ax.set_xlabel("Joyner-Boore distance, R_JB (km)", fontsize=11)
    ax.set_ylabel("Moment magnitude, M_w", fontsize=11)
    ax.set_title(f"{name}: M-R Scatter by Fault Mechanism", pad=12, fontsize=13, fontweight="bold")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="best", frameon=True, framealpha=0.95, facecolor="white", fontsize=10)
    save(fig, path)

def r2_bars(r2, title, path):
    fig, ax = plt.subplots(figsize=(14, 5.2), constrained_layout=True)
    v = np.asarray(r2, float)
    ax.bar(np.arange(len(v)), v, color="#0072B2", edgecolor="white", linewidth=0.5, alpha=0.9)
    ax.set_xlabel("Output index (0=PGA)")
    ax.set_ylabel("R2")
    ax.set_title(title, pad=10)
    # Clip only the upper bound, allow negative R2 to be visible
    ax.set_ylim(min(0.0, np.nanmin(v) * 1.05), 1.05)
    ax.grid(axis="y", alpha=0.2)
    save(fig, path)

def selected_scatter(ev, periods, label, has_pgv, path):
    yt, yp = 10 ** ev["y_true_log"], 10 ** ev["y_pred_log"]
    idx_mid = 1 if has_pgv else 1 + int(np.argmin(abs(periods - 0.2)))
    mid = "PGV" if has_pgv else f"SA {periods[idx_mid-1]:.3g}s"
    idx_sa = (2 if has_pgv else 1) + int(np.argmin(abs(periods - 1.0)))
    picks = [(0, "PGA"), (idx_mid, mid), (idx_sa, f"SA {periods[idx_sa-(2 if has_pgv else 1)]:.3g}s")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    for i, (ax, (idx, t)) in enumerate(zip(axes, picks)):
        x, y = yt[:, idx], yp[:, idx]
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = x[ok], y[ok]
        l = lims(np.r_[x, y], positive=True)
        ax.scatter(x, y, s=20, alpha=0.65, color="#0072B2", edgecolors="none")
        ax.plot(l, l, color="#222222", linestyle="--", linewidth=1, alpha=0.8)
        ax.set(xscale="log", yscale="log", xlim=l, ylim=l)
        ax.grid(True, which="both", alpha=0.2)
        # cap(ax, f"{t} | R2={ev['r2_per_output'][idx]:.4f}", i, wrap=32)
    fig.suptitle(label, fontsize=16, fontweight="bold")
    fig.supxlabel("Observed (original units, log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("Predicted (original units, log scale)", fontsize=14, fontweight="bold")
    save(fig, path)

# --- 3. Residuals (with bins) ---
def equal_count_bins(values, n_bins=10):
    values = np.asarray(values, dtype=float)
    if values.size == 0: return np.array([0.0, 1.0])
    probs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(values, probs)
    edges = np.unique(edges)
    if edges.size < 2:
        v = float(values[0])
        return np.array([v - 1e-8, v + 1e-8])
    edges = edges.astype(float)
    edges[0] -= 1e-10
    edges[-1] += 1e-10
    return edges

def _binned_residual_stats(x_feature, residual, n_bins=10):
    x_feature = np.asarray(x_feature, dtype=float)
    residual = np.asarray(residual, dtype=float)
    valid = np.isfinite(x_feature) & np.isfinite(residual)
    x_feature, residual = x_feature[valid], residual[valid]
    if x_feature.size < 5: return None
    edges = equal_count_bins(x_feature, n_bins=n_bins)
    bin_ids = np.digitize(x_feature, edges[1:-1], right=False)
    centers, means, stds = [], [], []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if np.sum(mask) < 3: continue
        x_bin, r_bin = x_feature[mask], residual[mask]
        centers.append(np.median(x_bin))
        means.append(np.mean(r_bin))
        stds.append(np.std(r_bin))
    if len(centers) == 0: return None
    return np.asarray(centers), np.asarray(means), np.asarray(stds)

def resid_plot(xte_raw, y_true_log_subset, y_pred_log_subset, labels, title, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    def _find_series(df, candidates):
        for c in candidates:
            if c in df.columns:
                return df[c].values
        return np.zeros(len(df))

    mags = _find_series(xte_raw, ["mag", "Earthquake Magnitude", "Magnitude", "M"])
    dists = _find_series(xte_raw, ["dist", "Joyner-Boore Dist. (km)", "Joyner_Boore_Rjb", "RJB"])
    
    for i, t in enumerate(labels):
        resid = y_true_log_subset[:, i] - y_pred_log_subset[:, i]
        
        # vs Mag
        ax = axes[0, i]
        ax.scatter(mags, resid, s=15, alpha=0.5, color="#1f77b4", edgecolors="none")
        ax.axhline(0, color="k", linestyle="--", alpha=0.7)
        stats = _binned_residual_stats(mags, resid, n_bins=10)
        if stats is not None:
            c, m, s = stats
            ax.errorbar(c, m, yerr=s, fmt='o', color='red', ecolor='black', capsize=3, elinewidth=1.5, markersize=5)
        ax.set_title(f"{t} Residual vs Magnitude", pad=10)
        ax.set_xlabel("Moment magnitude, Mw")
        ax.set_ylabel("Residual (log10 obs - log10 pred)")
        ax.grid(True, alpha=0.25)
        
        # vs Dist
        ax = axes[1, i]
        ax.scatter(dists, resid, s=15, alpha=0.5, color="#2ca02c", edgecolors="none")
        ax.axhline(0, color="k", linestyle="--", alpha=0.7)
        stats = _binned_residual_stats(dists, resid, n_bins=10)
        if stats is not None:
            c, m, s = stats
            ax.errorbar(c, m, yerr=s, fmt='o', color='red', ecolor='black', capsize=3, elinewidth=1.5, markersize=5)
        ax.set_xscale("log")
        ax.set_title(f"{t} Residual vs Distance", pad=10)
        ax.set_xlabel("Joyner-Boore distance, R_JB (km)")
        ax.set_ylabel("Residual (log10 obs - log10 pred)")
        ax.grid(True, which="both", alpha=0.25)

    fig.suptitle(title, fontsize=16, fontweight="bold")
    save(fig, path)

# --- 4. Attenuation ---
def _fit_log_attenuation(x_mw, x_rjb, y_im):
    mask = np.isfinite(x_mw) & np.isfinite(x_rjb) & np.isfinite(y_im) & (x_rjb > 0) & (y_im > 0)
    x_mw, x_rjb, y_im = x_mw[mask], x_rjb[mask], y_im[mask]
    if x_mw.size < 20: return None
    y = np.log10(y_im)
    X = np.column_stack([np.ones_like(x_mw), x_mw, np.log10(x_rjb), x_rjb])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coef

def _predict_attenuation_curve(coef, mw, rjb_grid):
    Xg = np.column_stack([np.ones_like(rjb_grid), np.full_like(rjb_grid, float(mw)), np.log10(rjb_grid), rjb_grid])
    y = np.power(10.0, Xg @ coef)
    return np.where(np.isfinite(y) & (y > 0), y, np.nan)

def plot_focused_attenuation(df_raw, sa_plot_specs, dataset_label, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes = axes.ravel()
    mw_vals = df_raw.get('Magnitude', df_raw.get('mag', df_raw.get('Earthquake Magnitude'))).values
    rjb_vals = df_raw.get('Joyner-Boore Dist. (km)', df_raw.get('dist')).values

    rjb_valid = rjb_vals[np.isfinite(rjb_vals) & (rjb_vals > 0)]
    if rjb_valid.size == 0:
        rjb_min, rjb_max = 1.0, 300.0
    else:
        rjb_min, rjb_max = float(np.min(rjb_valid)), float(np.max(rjb_valid))
    rjb_grid = np.logspace(np.log10(rjb_min), np.log10(rjb_max), 100)
    for i, (ax, spec) in enumerate(zip(axes, sa_plot_specs)):
        y_im = df_raw[spec['plot_col']].values
        ax.scatter(rjb_vals, y_im, c=mw_vals, cmap='viridis', s=10, alpha=0.5)
        coef = _fit_log_attenuation(mw_vals, rjb_vals, y_im)
        if coef is not None:
            for mw_line in [5.0, 6.0, 7.0]:
                y_line = _predict_attenuation_curve(coef, mw_line, rjb_grid)
                ax.plot(rjb_grid, y_line, label=f'Fit Mw={mw_line}', linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1, rjb_max)
        ax.margins(x=0)
        ax.set_title(spec['title'])
        ax.set_xlabel('Joyner-Boore distance, R_JB (km)')
        ax.set_ylabel(spec['ylabel'])
        ax.grid(True, which='both', alpha=0.2)
        ax.legend()
    fig.suptitle(f"{dataset_label} Attenuation", fontsize=16, fontweight="bold")
    save(fig, path)

# --- 5. Explain / SHAP ---
def plot_importance_bar(df_imp, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    show_df = df_imp.sort_values('importance', ascending=True)
    ax.barh(show_df['feature'], show_df['importance'], color='#4C78A8', edgecolor='white', linewidth=0.6, alpha=0.95)
    ax.set_xlim(0, show_df['importance'].max() * 1.08)
    ax.set_xlabel('Global importance (mean |local attribution|)')
    ax.set_title(title, pad=10)
    ax.grid(axis='x', alpha=0.25)
    save(fig, path)

# --- 6. Sigma Decomposition ---
def plot_sigma_curves(periods, sigma, tau, phi, title, path):
    periods = np.asarray(periods, dtype=float)
    p_plot = periods.copy()
    pos = periods[periods > 0]
    if pos.size > 0:
        p_plot[p_plot <= 0] = float(np.min(pos)) / 2.0
    
    fig, ax = plt.subplots(figsize=(10, 6.8), constrained_layout=True)
    ax.plot(p_plot, sigma, marker='o', linewidth=2.2, label='Total sigma', color='#0072B2')
    ax.plot(p_plot, tau, marker='s', linewidth=1.8, label='Inter-event sigma (tau)', color='#D55E00')
    ax.plot(p_plot, phi, marker='^', linewidth=1.8, label='Intra-event sigma (phi)', color='#009E73')
    ax.set_xscale('log')
    ax.set_xlabel('Period (s)')
    ax.set_ylabel('Standard Deviation (log10 units)')
    ax.set_title(title, pad=10)
    ax.grid(True, which='both', alpha=0.25)
    ax.legend()
    save(fig, path)

def calculate_sigma_decomposition(residuals, event_ids):
    """
    Decomposes total sigma into inter-event (tau) and intra-event (phi) components.
    
    residuals: (N, num_outputs)
    event_ids: (N,) - Array of event/earthquake IDs
    """
    num_outputs = residuals.shape[1]
    tau = np.zeros(num_outputs)
    phi = np.zeros(num_outputs)
    sigma_total = np.zeros(num_outputs)
    
    unique_events = np.unique(event_ids)
    
    for i in range(num_outputs):
        res = residuals[:, i]
        
        # Calculate event-term (delta B) as the mean residual per event
        event_means = []
        intra_residuals = []
        
        for eqid in unique_events:
            event_mask = (event_ids == eqid)
            event_res = res[event_mask]
            if len(event_res) == 0:
                continue
            
            mu_eq = float(np.mean(event_res))
            event_means.append(mu_eq)
            # Intra-event residual (delta W): standard ANOVA only utilizes events with >= 2 recordings
            if len(event_res) >= 2:
                intra_residuals.extend(event_res - mu_eq)
            
        # Fallback to all intra residuals if no multi-station events
        if len(intra_residuals) == 0 and len(unique_events) > 0:
            for eqid in unique_events:
                event_mask = (event_ids == eqid)
                event_res = res[event_mask]
                intra_residuals.extend(event_res - np.mean(event_res))

        tau[i] = float(np.std(event_means, ddof=1)) if len(event_means) > 1 else 0.0
        phi[i] = float(np.std(intra_residuals, ddof=1)) if len(intra_residuals) > 1 else 0.0
        sig_tot = np.sqrt(tau[i]**2 + phi[i]**2)
        if sig_tot == 0.0 and len(res) > 1:
            sig_tot = float(np.std(res, ddof=1))
        sigma_total[i] = sig_tot
        
    return sigma_total, tau, phi
