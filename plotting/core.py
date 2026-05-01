from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SEED = 42
TEST_SIZE = 0.15
VAL_FRAC = 0.15

DATA = Path("dataset")
MODELS = Path("results/tabnet-himalaya2")
PLOTS = Path("plots")
TABLES = Path("results/tabnet-himalaya2/tables")

NGA = DATA / "Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx"
HIM = DATA / "HimData-2.csv"
SRC_MODEL = MODELS / "source_model_tabnet_exp.zip"
TR_MODEL = MODELS / "final_transfer_model_exp.zip"

VS30 = {"A": 1500.0, "B": 1067.7, "C": 523.1, "D": 254.6, "E": 150.0}
NEHRP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
XCOLS = [
    "Earthquake Magnitude",
    "Joyner-Boore Dist. (km)",
    "Mechanism Based on Rake Angle",
    "NEHRP_Class_Encoded",
    "log10_Vs30_proxy",
    "log10_Rjb",
]

warnings.filterwarnings("ignore", category=FutureWarning, module="shap")
warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
warnings.filterwarnings("ignore", message=".*Tight layout not applied.*")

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


def pfloat(col):
    return float(col[1:-1])


def read_nga(**kw):
    return pd.read_excel(NGA, engine="calamine", **kw)


def raw_data():
    him = pd.read_csv(HIM).rename(columns={
        "Magnitude": "Earthquake Magnitude",
        "Joyner_Boore_Rjb": "Joyner-Boore Dist. (km)",
        "Fault_Mechanisc": "Mechanism Based on Rake Angle",
        "PGA": "PGA (g)",
    })
    him["Depth (km)"] = pd.to_numeric(him["depth"], errors="coerce")
    him["NEHRP_Class"] = him["Soil_site_class"].astype(str).str.strip().str.upper()
    him["NEHRP_Class"] = him["NEHRP_Class"].where(him["NEHRP_Class"].isin(VS30), np.nan)
    him["NEHRP_Class_Encoded"] = him["NEHRP_Class"].map(NEHRP).astype("float32")
    him["Vs30_proxy"] = him["NEHRP_Class"].map(VS30).astype("float32")

    head = read_nga(nrows=0)
    nga_p = sorted([c for c in head.columns if c.startswith("T") and c.endswith("S") and pfloat(c) <= 4.0], key=pfloat)
    depth_col = next((c for c in [
        "Hypocenter Depth (km)",
        "Depth to Top Of Fault Rupture Model",
        "Depth to Top of Shallowest Asperity (km)",
        "Depth to Basement Rock",
        "Depth to Franciscan Rock (km)",
    ] if c in head.columns), None)
    cols = [
        "EQID",
        "Station ID  No.",
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "PGA (g)",
        "PGV (cm/sec)",
        "Preferred NEHRP Based on Vs30",
        "Vs30 (m/s) selected for analysis",
    ] + nga_p + ([depth_col] if depth_col else [])
    nga = read_nga(usecols=cols)
    nga["Depth (km)"] = pd.to_numeric(nga[depth_col], errors="coerce") if depth_col else np.nan
    nga["NEHRP_Class"] = nga["Preferred NEHRP Based on Vs30"].astype(str).str.strip().str.upper().str[0]
    nga["NEHRP_Class"] = nga["NEHRP_Class"].where(nga["NEHRP_Class"].isin(VS30), np.nan)
    nga["NEHRP_Class_Encoded"] = nga["NEHRP_Class"].map(NEHRP).astype("float32")
    nga["Vs30_proxy"] = nga["NEHRP_Class"].map(VS30).astype("float32")

    him_p = [c for c in him.columns if c.startswith("T") and c.endswith("S") and pfloat(c) <= 4.0]
    common_p = sorted(set(him_p) & set(nga_p), key=pfloat)
    return nga, him, nga_p, common_p


def clean(df, periods, source=False):
    df = df.copy()
    cols = XCOLS[:3] + ["Vs30_proxy", "NEHRP_Class_Encoded", "PGA (g)"] + periods
    if source:
        cols.append("PGV (cm/sec)")
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    pos = ["Joyner-Boore Dist. (km)", "Vs30_proxy", "PGA (g)"] + periods + (["PGV (cm/sec)"] if source else [])
    for col in pos:
        df = df[df[col] > 0]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).reset_index(drop=True)
    df["log10_Rjb"] = np.log10(df["Joyner-Boore Dist. (km)"])
    df["log10_Vs30_proxy"] = np.log10(df["Vs30_proxy"])
    df["log10_PGA"] = np.log10(df["PGA (g)"])
    if source:
        df["log10_PGV"] = np.log10(df["PGV (cm/sec)"])
    for col in periods:
        df[f"log10_{col}"] = np.log10(df[col])
    logs = ["log10_Rjb", "log10_Vs30_proxy", "log10_PGA"] + [f"log10_{p}" for p in periods]
    if source:
        logs.append("log10_PGV")
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=logs).reset_index(drop=True)


def data():
    nga_raw, him_raw, nga_p, common_p = raw_data()
    nga = clean(nga_raw, nga_p, source=True)
    him = clean(him_raw, common_p, source=False)
    ysrc_cols = ["log10_PGA", "log10_PGV"] + [f"log10_{p}" for p in nga_p]
    ytr_cols = ["log10_PGA"] + [f"log10_{p}" for p in common_p]
    keep = [ysrc_cols.index(c) for c in ytr_cols]

    xs = nga[XCOLS].values.astype("float32")
    ys = nga[ysrc_cols].values.astype("float32")
    xh = him[XCOLS].values.astype("float32")
    yh = him[ytr_cols].values.astype("float32")
    idxs = np.arange(len(nga))
    idxh = np.arange(len(him))

    xs_tr_raw, xs_te_raw, ys_tr_raw, ys_te_raw, idxs_tr, idxs_te = train_test_split(
        xs, ys, idxs, test_size=TEST_SIZE, random_state=SEED
    )
    xh_tr_raw, xh_te_raw, yh_tr_raw, yh_te_raw, idxh_tr, idxh_te = train_test_split(
        xh, yh, idxh, test_size=TEST_SIZE, random_state=SEED
    )

    sx = StandardScaler()
    xs_tr = sx.fit_transform(xs_tr_raw).astype("float32")
    xs_te = sx.transform(xs_te_raw).astype("float32")
    xh_tr = sx.transform(xh_tr_raw).astype("float32")
    xh_te = sx.transform(xh_te_raw).astype("float32")
    sy_src = StandardScaler().fit(ys_tr_raw)
    sy_tr = StandardScaler().fit(ys_tr_raw[:, keep])

    ys_tr_s = sy_src.transform(ys_tr_raw).astype("float32")
    ys_te_s = sy_src.transform(ys_te_raw).astype("float32")
    yh_tr_s = sy_tr.transform(yh_tr_raw).astype("float32")
    yh_te_s = sy_tr.transform(yh_te_raw).astype("float32")

    ns = int(len(xs_tr) * VAL_FRAC)
    nh = int(len(xh_tr) * VAL_FRAC)
    return {
        "nga_raw": nga_raw,
        "him_raw": him_raw,
        "nga": nga,
        "him": him,
        "nga_p": nga_p,
        "common_p": common_p,
        "ysrc_cols": ysrc_cols,
        "ytr_cols": ytr_cols,
        "keep": keep,
        "sx": sx,
        "src": {
            "xtr": xs_tr[ns:],
            "xte": xs_te,
            "xte_raw": xs_te_raw,
            "yte_s": ys_te_s,
            "yte_raw": ys_te_raw,
            "idxte": idxs_te,
            "sy": sy_src,
            "periods": np.array([pfloat(p) for p in nga_p]),
            "offset": 2,
            "df_test": nga.iloc[idxs_te].reset_index(drop=True),
        },
        "tr": {
            "xtr": xh_tr[nh:],
            "xte": xh_te,
            "xte_raw": xh_te_raw,
            "yte_s": yh_te_s,
            "yte_raw": yh_te_raw,
            "idxte": idxh_te,
            "sy": sy_tr,
            "periods": np.array([pfloat(p) for p in common_p]),
            "offset": 1,
            "df_test": him.iloc[idxh_te].reset_index(drop=True),
        },
    }


def load_model(path):
    m = TabNetRegressor(device_name="cuda" if torch.cuda.is_available() else "cpu", verbose=0)
    m.load_model(str(path))
    return m


def models():
    return {"src": load_model(SRC_MODEL), "tr": load_model(TR_MODEL)}


def predict(m, x):
    return m.predict(x.astype("float32"))


def eval_scaled(y_true_s, y_pred_s, sy, label):
    yt = sy.inverse_transform(y_true_s)
    yp = sy.inverse_transform(y_pred_s)
    yt_org = 10 ** yt
    yp_org = 10 ** yp
    return {
        "label": label,
        "r2": float(r2_score(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": float(mean_squared_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mape": float(np.mean(np.abs((yt_org - yp_org) / (yt_org + 1e-12))) * 100),
        "r2_per_output": [float(r2_score(yt[:, i], yp[:, i])) for i in range(yt.shape[1])],
        "y_true_log": yt,
        "y_pred_log": yp,
    }


def lims(vals, positive=False, q=(0.01, 0.99), pad=0.06):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if positive:
        v = v[v > 0]
    if v.size == 0:
        return None
    lo, hi = np.quantile(v, q)
    if positive:
        lo = max(lo, np.min(v[v > 0]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(v)), float(np.max(v))
    if hi <= lo:
        hi = lo + 1.0
    if positive:
        return max(lo / (1 + pad), np.finfo(float).tiny), hi * (1 + pad)
    span = hi - lo
    return lo - pad * span, hi + pad * span


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
