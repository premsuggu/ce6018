import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from core import TABLES, data, eval_scaled, models, pfloat, predict


def period_label(col):
    return f"PSA_{pfloat(col):g}s"


def output_labels(cols):
    out = []
    for c in cols:
        if c == "log10_PGA":
            out.append("PGA")
        elif c == "log10_PGV":
            out.append("PGV")
        elif c.startswith("log10_T"):
            out.append(period_label(c.replace("log10_", "")))
        else:
            out.append(c.replace("log10_", ""))
    return out


def summary_row(name, values):
    s = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return {"Parameter": name, "Min": np.nan, "Max": np.nan, "Mean": np.nan, "Median": np.nan, "STD": np.nan, "Skewness": np.nan, "Kurtosis": np.nan}
    return {"Parameter": name, "Min": s.min(), "Max": s.max(), "Mean": s.mean(), "Median": s.median(), "STD": s.std(ddof=1), "Skewness": s.skew(), "Kurtosis": s.kurtosis()}


def data_stats(df, periods, label, pgv=False):
    rows = [
        summary_row("Mw", df["Earthquake Magnitude"]),
        summary_row("Rjb", df["Joyner-Boore Dist. (km)"]),
        summary_row("log10(Rjb)", df["log10_Rjb"]),
        summary_row("log10(Vs30_proxy)", df["log10_Vs30_proxy"]),
    ]
    if "Depth (km)" in df:
        rows.append(summary_row("Depth", df["Depth (km)"]))
    rows.append(summary_row("PGA", df["log10_PGA"]))
    if pgv:
        rows.append(summary_row("PGV", df["log10_PGV"]))
    rows += [summary_row(period_label(p), df[f"log10_{p}"]) for p in periods]
    out = pd.DataFrame(rows)
    out.insert(0, "Dataset", label)
    nums = [c for c in out.columns if c not in ["Dataset", "Parameter"]]
    out[nums] = out[nums].round(4)
    return out


def corr(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def slope(y, x):
    den = float(np.sum(x ** 2))
    return np.nan if den <= 0 or not np.isfinite(den) else float(np.sum(y * x) / den)


def r0sq(y, yhat, k):
    den = float(np.sum((y - np.mean(y)) ** 2))
    if den <= 0 or not np.isfinite(den) or not np.isfinite(k):
        return np.nan
    return float(1.0 - np.sum((y - k * yhat) ** 2) / den)


def eval_table(ev, cols, label):
    yt = np.asarray(ev["y_true_log"], dtype=float)
    yp = np.asarray(ev["y_pred_log"], dtype=float)
    rows = []
    for i, name in enumerate(output_labels(cols)):
        obs, pred = yt[:, i], yp[:, i]
        ok = np.isfinite(obs) & np.isfinite(pred)
        obs, pred = obs[ok], pred[ok]
        r = corr(obs, pred)
        k = slope(obs, pred)
        kp = slope(pred, obs)
        r0 = r0sq(obs, pred, k)
        r0p = r0sq(pred, obs, kp)
        rb2 = np.nan
        if np.isfinite(r) and np.isfinite(r0):
            rb2 = float((r ** 2) * (1.0 - np.sqrt(abs((r ** 2) - r0))))
        rows.append({
            "Dataset": label,
            "Parameter": name,
            "R": r,
            "K": k,
            "K_prime": kp,
            "Rb2": rb2,
            "R0_sq": r0,
            "R0_prime_sq": r0p,
            "R2": float(r2_score(obs, pred)),
            "MAE": float(mean_absolute_error(obs, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(obs, pred))),
            "MAPE_percent": float(np.mean(np.abs((10 ** obs - 10 ** pred) / (10 ** obs + 1e-12))) * 100),
        })
    out = pd.DataFrame(rows)
    nums = [c for c in out.columns if c not in ["Dataset", "Parameter"]]
    out[nums] = out[nums].round(4)
    return out


def event_ids(df, prefix):
    if "EQID" in df:
        return df["EQID"].astype(str).values
    mw = pd.to_numeric(df["Earthquake Magnitude"], errors="coerce").round(2)
    rjb = pd.to_numeric(df["Joyner-Boore Dist. (km)"], errors="coerce").round(2)
    return (prefix + "_" + mw.astype(str) + "_" + rjb.astype(str)).values


def sigma_parts(df, yt, yp, prefix):
    s = df.reset_index(drop=True).iloc[:len(yt)].copy()
    resid_cols = []
    s["event_id"] = event_ids(s, prefix)
    for i in range(yt.shape[1]):
        c = f"resid_{i}"
        s[c] = yt[:, i] - yp[:, i]
        resid_cols.append(c)
    grouped = s.groupby("event_id")
    tau = np.sqrt(grouped[resid_cols].mean().var(axis=0, ddof=1).values)
    phi = np.sqrt(grouped[resid_cols].var(ddof=1).mean(axis=0, skipna=True).values)
    return s, resid_cols, tau, phi


def first_col(df, names):
    return next((c for c in names if c in df.columns), None)


def sigma_table(df, resid_cols, tau, phi, cols, label, station_names):
    n = min(len(cols), len(resid_cols), len(tau), len(phi))
    station = first_col(df, station_names)
    if station:
        delta_s = df.assign(**{station: df[station].astype(str)}).groupby(station)[resid_cols[:n]].mean().std(axis=0, ddof=1).values
    else:
        delta_s = np.full(n, np.nan)
    db = np.asarray(tau[:n], float)
    dws = np.asarray(phi[:n], float)
    total = np.sqrt(np.nan_to_num(db) ** 2 + np.nan_to_num(delta_s) ** 2 + np.nan_to_num(dws) ** 2)
    single = np.sqrt(np.nan_to_num(db) ** 2 + np.nan_to_num(dws) ** 2)
    out = pd.DataFrame({
        "Dataset": label,
        "Parameter": output_labels(cols)[:n],
        "Between_event_delta_B": db,
        "Site_to_site_delta_S": delta_s[:n],
        "Within_event_single_event_delta_WS": dws,
        "Total_sigma": total,
        "Single_station_sigma": single,
    })
    nums = [c for c in out.columns if c not in ["Dataset", "Parameter"]]
    out[nums] = out[nums].round(4)
    return out


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    d = data()
    ms = models()
    src_ev = eval_scaled(d["src"]["yte_s"], predict(ms["src"], d["src"]["xte"]), d["src"]["sy"], "source")
    tr_ev = eval_scaled(d["tr"]["yte_s"], predict(ms["tr"], d["tr"]["xte"]), d["tr"]["sy"], "transfer")

    data_stats(d["nga"], d["nga_p"], "NGA-West2 source", True).to_csv(TABLES / "source_data_stats.csv", index=False)
    data_stats(d["him"], d["common_p"], "Himalayan transfer", False).to_csv(TABLES / "transfer_data_stats.csv", index=False)
    eval_table(src_ev, d["ysrc_cols"], "NGA-West2 source").to_csv(TABLES / "source_evaluation_stats_by_output.csv", index=False)
    eval_table(tr_ev, d["ytr_cols"], "Himalayan transfer").to_csv(TABLES / "transfer_evaluation_stats_by_output.csv", index=False)

    src_df, src_res, tau_s, phi_s = sigma_parts(d["src"]["df_test"], src_ev["y_true_log"], src_ev["y_pred_log"], "NGA")
    tr_df, tr_res, tau_t, phi_t = sigma_parts(d["tr"]["df_test"], tr_ev["y_true_log"], tr_ev["y_pred_log"], "HIM")
    sigma_table(src_df, src_res, tau_s, phi_s, d["ysrc_cols"], "NGA-West2 source", ["Station ID  No.", "Station ID No.", "Station_Code", "station_id"]).to_csv(TABLES / "source_sigma_related_stats.csv", index=False)
    sigma_table(tr_df, tr_res, tau_t, phi_t, d["ytr_cols"], "Himalayan transfer", ["Station_Code", "Station ID  No.", "Station ID No.", "station_id"]).to_csv(TABLES / "transfer_sigma_related_stats.csv", index=False)
    print("saved:", TABLES)


if __name__ == "__main__":
    main()
