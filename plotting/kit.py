import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core import PLOTS, VS30, NEHRP, XCOLS, data, eval_scaled, lims, models, pfloat, predict, save
from tables import sigma_parts


FIG = PLOTS / "figs"
COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#222222"]


def cap(ax, text, i, wrap=44):
    import textwrap
    ax.set_title("")
    s = f"({chr(97+i)}) {text}"
    if len(s) > wrap:
        s = textwrap.fill(s, wrap)
    ax.set_xlabel((ax.get_xlabel() + "\n\n" if ax.get_xlabel() else "") + s, linespacing=1.2)


def bounded(s, lo=None, hi=None):
    x = pd.to_numeric(s, errors="coerce")
    if lo is not None:
        x = x[x >= lo]
    if hi is not None:
        x = x[x <= hi]
    return x.dropna()


def _mechanism_class(mech_series):
    text = mech_series.astype(str).str.strip().str.lower()
    code = pd.to_numeric(mech_series, errors="coerce")
    out = pd.Series(index=mech_series.index, dtype="object")
    out[code == 0] = "Strike slip"
    out[code == 1] = "Normal fault"
    out[code == 2] = "Thrust fault"
    out[(out.isna()) & text.str.contains("normal", na=False)] = "Normal fault"
    out[(out.isna()) & text.str.contains("reverse|thrust", na=False)] = "Thrust fault"
    out[(out.isna()) & text.str.contains("strike", na=False)] = "Strike slip"
    out[(out.isna()) & (code >= -45) & (code <= 45)] = "Strike slip"
    out[(out.isna()) & (code > 45) & (code < 135)] = "Thrust fault"
    out[(out.isna()) & ((code >= 135) | (code <= -135))] = "Strike slip"
    out[(out.isna()) & (code > -135) & (code < -45)] = "Normal fault"
    return out.fillna("Undefined")


def eda_frame(df, source=False):
    out = df.copy()
    out["Magnitude_for_EDA"] = pd.to_numeric(out["Earthquake Magnitude"], errors="coerce")
    out["Rjb_for_EDA"] = pd.to_numeric(out["Joyner-Boore Dist. (km)"], errors="coerce")
    out["Vs30_for_EDA"] = pd.to_numeric(out["Vs30 (m/s) selected for analysis"] if source else out["Vs30_proxy"], errors="coerce")
    out["Depth_for_EDA"] = pd.to_numeric(out["Depth (km)"] if source else out["depth"], errors="coerce")
    out["Mechanism_Class"] = _mechanism_class(out["Mechanism Based on Rake Angle"])
    valid = (out["Mechanism_Class"] != "Undefined") & out["NEHRP_Class"].isin(VS30)
    return out[valid].dropna(subset=["Magnitude_for_EDA", "Rjb_for_EDA", "Depth_for_EDA", "Vs30_for_EDA"])


def hist(ax, x, title, xlabel, log=False, color="#4C78A8"):
    x = x[np.isfinite(x)]
    if x.empty: return
    if log: x = x[x > 0]
    l = lims(x, positive=log)
    if l:
        x = x[(x >= l[0]) & (x <= l[1])]
        ax.set_xlim(*l)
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
    hist(ax[0], df["Magnitude_for_EDA"], f"{name}: Magnitude", "Mw", False, COL[0])
    hist(ax[1], df["Rjb_for_EDA"], f"{name}: Distance", "RJB (km)", True, COL[1])
    hist(ax[2], df["Depth_for_EDA"], f"{name}: Depth", "Depth (km)", False, COL[2])
    hist(ax[3], df["Vs30_for_EDA"], f"{name}: Vs30", "Vs30 (m/s)", True, COL[3])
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
    pal = {"Strike slip": COL[0], "Normal fault": COL[4], "Thrust fault": COL[2]}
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
        ax.scatter(x, y, s=20, alpha=0.65, color=COL[0], edgecolors="none")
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
    ax.loglog(periods, mp, color=COL[0], linewidth=2.2, label="Predicted median")
    ax.fill_between(periods, p10, p90, color=COL[0], alpha=0.15, label="Predicted P10-P90")
    ax.set_xlim(float(np.nanmin(periods)), float(np.nanmax(periods)))
    ax.set_ylim(*lims(np.r_[mt, mp, p10, p90], positive=True))
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("SA (g)")
    ax.set_title(title, pad=10)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white")
    save(fig, path)


def spec_pred(m, sx, sy, kind, mw, rjb, mech, cls, periods):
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
    return periods, 10 ** y_log[start:start + len(periods)]


def param_panel(m, sx, sy, kind, periods, label, path, mw=6.5, rjb=20, mech=0, cls="B"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes = axes.ravel()
    sets = [
        ([(f"R_jb={r:g} km", *spec_pred(m, sx, sy, kind, mw, r, mech, cls, periods)) for r in [5, 25, 50, 100]], f"Varying R_jb (M_w={mw:g})"),
        ([(f"M_w={mm:g}", *spec_pred(m, sx, sy, kind, mm, rjb, mech, cls, periods)) for mm in [4.5, 5.5, 6.5, 7.5]], f"Varying M_w (R_jb={rjb:g} km)"),
        ([(f"Site {c}", *spec_pred(m, sx, sy, kind, mw, rjb, mech, c, periods)) for c in ["B", "C", "D", "E"]], f"Varying Site (R_jb={rjb:g} km)"),
        ([(l, *spec_pred(m, sx, sy, kind, mw, rjb, mv, cls, periods)) for mv, l in [(0, "Strike-slip"), (1, "Normal"), (2, "Thrust")]], "Varying Mechanism"),
    ]
    for i, (ax, (curves, title)) in enumerate(zip(axes, sets)):
        ys = []
        for j, (lab, p, y) in enumerate(curves):
            ys.append(y)
            ax.loglog(p, y, linewidth=2, color=COL[j % len(COL)], label=lab)
        ax.set_xlim(float(np.nanmin(periods)), float(np.nanmax(periods)))
        ax.set_ylim(*lims(np.concatenate(ys), positive=True, q=(0, 1)))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white", fontsize=9)
        cap(ax, title, i, wrap=48)
    fig.suptitle(f"Parametric study: {label}", fontsize=16, fontweight="bold")
    fig.supxlabel("Period (s, log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("PSA (g)", fontsize=14, fontweight="bold")
    save(fig, path)


def fit_att(df, col):
    d = df[["Earthquake Magnitude", "Joyner-Boore Dist. (km)", col]].dropna()
    d = d[(d["Joyner-Boore Dist. (km)"] > 0) & (d[col] > 0)]
    y = np.log10(d[col].values)
    x = np.column_stack([np.ones(len(d)), d["Earthquake Magnitude"], np.log10(d["Joyner-Boore Dist. (km)"]), d["Joyner-Boore Dist. (km)"]])
    return np.linalg.lstsq(x, y, rcond=None)[0], d


def attenuation(df, periods, label, path):
    specs = [("PGA", "PGA (g)")]
    for t in [0.1, 1.0, 3.0]:
        p = min(periods, key=lambda c: abs(pfloat(c) - t))
        specs.append((f"SA target={t:.1f}s, used={pfloat(p):.3f}s", p))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    handles, labels = [], []
    for i, (ax, (title, col)) in enumerate(zip(axes.ravel(), specs)):
        coef, d = fit_att(df, col)
        xl = lims(d["Joyner-Boore Dist. (km)"], positive=True)
        bins = pd.cut(d["Earthquake Magnitude"], [4, 5, 6, 7, 8], labels=["4.0<M_w<5.0", "5.0<M_w<6.0", "6.0<M_w<7.0", "7.0<M_w<8.0"], include_lowest=True, right=False)
        yall = [d[col].values]
        for j, b in enumerate(bins.cat.categories):
            s = d[bins == b]
            if len(s):
                h = ax.scatter(s["Joyner-Boore Dist. (km)"], s[col], s=14, alpha=0.65, color=COL[j], edgecolors="none", label=str(b))
                if str(b) not in labels:
                    handles.append(h); labels.append(str(b))
        rg = np.geomspace(xl[0], xl[1], 250)
        for j, mw in enumerate([4.5, 5.5, 6.5, 7.5]):
            yy = 10 ** (np.column_stack([np.ones_like(rg), np.full_like(rg, mw), np.log10(rg), rg]) @ coef)
            yall.append(yy)
            h = ax.plot(rg, yy, color=COL[(j+4) % len(COL)], linewidth=2, label=f"M_w={mw:.1f}")[0]
            if f"M_w={mw:.1f}" not in labels:
                handles.append(h); labels.append(f"M_w={mw:.1f}")
        ax.set(xscale="log", yscale="log", xlim=xl, ylim=lims(np.concatenate(yall), positive=True))
        ax.grid(True, which="both", alpha=0.18)
        cap(ax, title, i, wrap=44)
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(f"Focused attenuation plots ({label})\n", fontsize=16, fontweight="bold")
    fig.supxlabel("R_JB, km (log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("Ground motion intensity (g, log scale)", fontsize=14, fontweight="bold")
    save(fig, path)


def resid_plot(xraw, yt, yp, names, label, path):
    feats = [("Mw", 0), ("RJB", 1), ("log10(Vs30_proxy)", 4)]
    res = yt - yp
    fig, axes = plt.subplots(len(names), len(feats), figsize=(6 * len(feats), 5.1 * len(names)), squeeze=False, constrained_layout=False)
    for i, tn in enumerate(names):
        for j, (fn, fi) in enumerate(feats):
            ax = axes[i, j]
            x, r = xraw[:, fi], res[:, i]
            ax.scatter(x, r, alpha=0.5, s=16, color=COL[0], edgecolors="none", label="Sample residuals")
            order = np.argsort(x)
            chunks = np.array_split(order, 10)
            cen, mu, sd = [], [], []
            for ch in chunks:
                if len(ch) >= 3:
                    cen.append(np.median(x[ch])); mu.append(np.mean(r[ch])); sd.append(np.std(r[ch]))
            ax.errorbar(cen, mu, yerr=sd, fmt="o", color="#d62728", ecolor="#222222", elinewidth=1.7, capsize=3, markersize=5.5, label="Bin mean +/- std")
            ax.axhline(0, color="#222222", linestyle="--", linewidth=1, alpha=0.85)
            ax.set_xlim(*lims(x)); ax.set_ylim(*lims(r)); ax.grid(alpha=0.25)
            cap(ax, f"{tn} vs {fn}", i * len(feats) + j, wrap=42)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=2, frameon=False, fontsize=12)
    fig.suptitle(f"{label}: binned residual diagnostics", fontsize=17, fontweight="bold", y=0.985)
    fig.supxlabel("Predictor value", fontsize=16, fontweight="bold", y=0.095)
    fig.supylabel("Residual (true - pred, log10 units)", fontsize=16, fontweight="bold", x=0.015)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.23, wspace=0.24, hspace=0.52)
    save(fig, path)


def sigma_curve(periods, sigma, tau, phi, title, path):
    p = np.asarray(periods, float).copy()
    pos = p[p > 0]
    pga = float(np.min(pos)) / 2
    p[p <= 0] = pga
    fig, ax = plt.subplots(figsize=(10, 6.8), constrained_layout=False)
    ax.plot(p, sigma, marker="o", linewidth=2.2, label="Total sigma", color=COL[0])
    ax.plot(p, tau, marker="s", linewidth=1.8, label="Inter-event sigma (tau)", color=COL[4])
    ax.plot(p, phi, marker="^", linewidth=1.8, label="Intra-event sigma (phi)", color=COL[2])
    ax.set_xscale("log")
    ax.set_ylim(*lims(np.r_[sigma, tau, phi], positive=True, q=(0, 1)))
    anchors = np.array([0.01, .02, .05, .1, .2, .5, 1, 2, 3, 4])
    ticks = np.array(sorted(set([pga] + [float(pos[np.argmin(abs(pos-a))]) for a in anchors])))
    ax.set_xticks(ticks)
    ax.set_xticklabels(["PGA"] + [f"{t:.3g}" for t in ticks if t > pga], rotation=35, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Period (s, log scale)", fontsize=16, fontweight="bold", labelpad=10)
    ax.set_ylabel("Sigma (log units)", fontsize=16, fontweight="bold", labelpad=10)
    ax.set_title(title, pad=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, framealpha=0.9, facecolor="white", fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.90, bottom=0.30)
    save(fig, path)
