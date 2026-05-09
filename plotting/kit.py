import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core import PLOTS, VS30, NEHRP, XCOLS, data, eval_scaled, lims, models, pfloat, save

FIG = PLOTS / "figs"
COL = ["#d62728", "#2ca02c", "#1f77b4", "#111111", "#9467bd", "#8c564b", "#e377c2"]

def cap(ax, text, i, wrap=44):
    import textwrap
    ax.set_title("")
    s = f"({chr(97+i)}) {text}"
    if len(s) > wrap:
        s = textwrap.fill(s, wrap)
    ax.set_xlabel((ax.get_xlabel() + "\n\n" if ax.get_xlabel() else "") + s, linespacing=1.2)

def _mechanism_label(mech):
    """Maps a mechanism code or rake angle to a descriptive label."""
    m = float(mech)
    if -135.0 <= m <= -45.0: return 'Normal'
    if 45.0 <= m <= 135.0: return 'Thrust'
    if m == 1: return 'Normal'
    if m == 2: return 'Thrust'
    return 'Strike slip'

def spec_pred(m, sx, sy, kind, mw, rjb, mech, cls, periods):
    """Generates a parametric spectrum prediction."""
    x = pd.DataFrame([{
        "Earthquake Magnitude": mw,
        "Joyner-Boore Dist. (km)": rjb,
        "Mechanism Based on Rake Angle": mech,
        "NEHRP_Class_Encoded": NEHRP[cls],
        "log10_Vs30_proxy": np.log10(VS30[cls]),
        "log10_Rjb": np.log10(rjb),
    }])[XCOLS].values.astype("float32")
    
    y_scaled = m.predict(sx.transform(x).astype("float32"))
    y_log = sy.inverse_transform(y_scaled)[0]
    start = 2 if kind == "src" else 1
    sa_vals = 10 ** y_log[start:start + len(periods)]
    return periods, np.nan_to_num(sa_vals, nan=1e-12)

def param_panel(m, sx, sy, kind, periods, label, path, mw=6.5, rjb=20, mech=0, cls="B", df_for_mechs=None):
    """Generates a 2x2 parametric study panel."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes = axes.ravel()
    
    # Mechanism values from data if available, else standard codes
    if df_for_mechs is not None:
        mech_vals = sorted(df_for_mechs["Mechanism Based on Rake Angle"].unique())
    else:
        mech_vals = [0, 1, 2] if kind == "src" else [0, 1]

    sets = [
        ([(f"R_jb={r:g} km", *spec_pred(m, sx, sy, kind, mw, r, mech, cls, periods)) for r in [5, 25, 50, 75]], 
         f"M_w={mw:.1f}, V_s30={VS30[cls]:.0f} m/s, {_mechanism_label(mech)}"),
        
        ([(f"M_w={mm:g}", *spec_pred(m, sx, sy, kind, mm, rjb, mech, cls, periods)) for mm in [4.5, 5.5, 6.5, 7.5]], 
         f"R_jb={rjb:.0f} km, V_s30={VS30[cls]:.0f} m/s, {_mechanism_label(mech)}"),
        
        ([(f"Site {c}", *spec_pred(m, sx, sy, kind, mw, rjb, mech, c, periods)) for c in ["B", "C", "D", "E"]], 
         f"M_w={mw:.1f}, R_jb={rjb:.0f} km, {_mechanism_label(mech)}"),
        
        ([(f"{_mechanism_label(mv)} ({mv:g})", *spec_pred(m, sx, sy, kind, mw, rjb, mv, cls, periods)) for mv in mech_vals], 
         f"M_w={mw:.1f}, R_jb={rjb:.0f} km, V_s30={VS30[cls]:.0f} m/s"),
    ]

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

def eda_frame(df, source=False):
    out = df.copy()
    out["Magnitude_for_EDA"] = pd.to_numeric(out["Earthquake Magnitude"], errors="coerce")
    out["Rjb_for_EDA"] = pd.to_numeric(out["Joyner-Boore Dist. (km)"], errors="coerce")
    out["Vs30_for_EDA"] = pd.to_numeric(out["Vs30_proxy"], errors="coerce")
    out["Depth_for_EDA"] = pd.to_numeric(out["Depth (km)"], errors="coerce")
    out["Mechanism_Class"] = out["Mechanism Based on Rake Angle"].apply(_mechanism_label)
    valid = out["NEHRP_Class"].isin(VS30)
    return out[valid].dropna(subset=["Magnitude_for_EDA", "Rjb_for_EDA", "Depth_for_EDA", "Vs30_for_EDA"])

def hist(ax, x, title, xlabel, log=False, color="#4C78A8"):
    x = x[np.isfinite(x)]
    if x.empty: return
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

def eda_panel(df, name, path):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    ax = ax.ravel()
    hist(ax[0], df["Magnitude_for_EDA"], f"{name}: Magnitude", "Mw", False, "#0072B2")
    hist(ax[1], df["Rjb_for_EDA"], f"{name}: Distance", "RJB (km)", True, "#E69F00")
    hist(ax[2], df["Depth_for_EDA"], f"{name}: Depth", "Depth (km)", False, "#009E73")
    hist(ax[3], df["Vs30_for_EDA"], f"{name}: Vs30", "Vs30 (m/s)", True, "#CC79A7")
    bar(ax[4], df["NEHRP_Class"], f"{name}: Site class", "Site class")
    bar(ax[5], df["Mechanism_Class"], f"{name}: Mechanism", "Mechanism class")
    for i, a in enumerate(ax):
        a.set_xlabel("")
        a.set_ylabel("")
        cap(a, ["Magnitude", "Distance", "Depth", "Vs30", "Site class", "Mechanism"][i], i)
    fig.suptitle(f"{name} - EDA distributions", fontsize=16, fontweight="bold")
    fig.supxlabel("Value / category", fontsize=14, fontweight="bold")
    fig.supylabel("Count", fontsize=14, fontweight="bold")
    save(fig, path)

def mr_scatter(df, name, path):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    pal = {"Strike slip": "#0072B2", "Normal": "#D55E00", "Thrust": "#009E73"}
    for g, sub in df.groupby("Mechanism_Class"):
        if g not in pal: continue
        ax.scatter(sub["Rjb_for_EDA"], sub["Magnitude_for_EDA"], s=20, alpha=0.65, label=g, color=pal[g], edgecolors="none")
    ax.set_xscale("log")
    ax.set_xlim(*lims(df["Rjb_for_EDA"], positive=True))
    ax.set_ylim(*lims(df["Magnitude_for_EDA"], q=(0, 1)))
    ax.set_xlabel("Joyner-Boore distance, R_JB (km)")
    ax.set_ylabel("Moment magnitude, M_w")
    ax.set_title(f"{name}: M-R scatter by Mechanism", pad=10)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white")
    save(fig, path)

def r2_bars(r2, title, path):
    fig, ax = plt.subplots(figsize=(14, 5.2), constrained_layout=True)
    v = np.asarray(r2, float)
    ax.bar(np.arange(len(v)), v, color="#0072B2", edgecolor="white", linewidth=0.5, alpha=0.9)
    ax.set_xlabel("Output index (0=PGA)")
    ax.set_ylabel("R2")
    ax.set_title(title, pad=10)
    ax.set_ylim(max(-0.2, np.nanmin(v) - 0.05), 1.05)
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
        cap(ax, f"{t} | R2={ev['r2_per_output'][idx]:.4f}", i, wrap=32)
    fig.suptitle(label, fontsize=16, fontweight="bold")
    fig.supxlabel("Observed (original units, log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("Predicted (original units, log scale)", fontsize=14, fontweight="bold")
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
