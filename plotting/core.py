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

# Re-use constants and logic from src for consistency
import sys
sys.path.append('src')
from data_loader import (
    RANDOM_SEED, TEST_SIZE, CLASS_MEAN_VS30, NEHRP_TO_INT,
    load_nga_data, load_him_data, get_train_val_test_split
)

SEED = RANDOM_SEED
DATA = Path("dataset")
MODELS = Path("results/models/tabnet")
PLOTS = Path("plots")

SRC_MODEL_PATH = MODELS / "source_model_tabnet.zip"
TR_MODEL_PATH = MODELS / "final_transfer_model.zip"

VS30 = CLASS_MEAN_VS30
NEHRP = NEHRP_TO_INT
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

def data():
    """Loads and splits data exactly like training scripts to ensure scaler alignment."""
    # Load Source (NGA)
    nga_clean, nga_period_cols = load_nga_data()
    source_output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]
    
    X_src = nga_clean[XCOLS].values
    y_src = nga_clean[source_output_cols].values
    X_src_tr, X_src_val, X_src_te, y_src_tr, y_src_val, y_src_te, _, _, idx_src_te = get_train_val_test_split(X_src, y_src)
    
    # Load Transfer (Him)
    him_clean, common_periods, keep, _ = load_him_data()
    transfer_output_cols = ['log10_PGA'] + [f'log10_{p}' for p in common_periods]
    
    X_him = him_clean[XCOLS].values
    y_him = him_clean[transfer_output_cols].values
    X_him_tr, X_him_val, X_him_te, y_him_tr, y_him_val, y_him_te, _, _, idx_him_te = get_train_val_test_split(X_him, y_him)

    # Scalers
    sx = StandardScaler().fit(X_src_tr)
    sy_src = StandardScaler().fit(y_src_tr)
    sy_tr = StandardScaler().fit(y_src_tr[:, keep]) # Transfer uses Source subset stats

    return {
        "nga": nga_clean,
        "him": him_clean,
        "sx": sx,
        "src": {
            "xte": sx.transform(X_src_te),
            "yte_s": sy_src.transform(y_src_te),
            "yte_raw": y_src_te,
            "sy": sy_src,
            "periods": np.array([pfloat(p) for p in nga_period_cols]),
            "offset": 2,
            "df_test": nga_clean.iloc[idx_src_te].reset_index(drop=True),
        },
        "tr": {
            "xte": sx.transform(X_him_te),
            "yte_s": sy_tr.transform(y_him_te),
            "yte_raw": y_him_te,
            "sy": sy_tr,
            "periods": np.array([pfloat(p) for p in common_periods]),
            "offset": 1,
            "df_test": him_clean.iloc[idx_him_te].reset_index(drop=True),
        },
    }

def load_model(path):
    m = TabNetRegressor(device_name="cuda" if torch.cuda.is_available() else "cpu", verbose=0)
    if not path.exists():
        print(f"Warning: Model not found at {path}")
        return None
    m.load_model(str(path))
    return m

def models():
    return {"src": load_model(SRC_MODEL_PATH), "tr": load_model(TR_MODEL_PATH)}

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
    if positive: v = v[v > 0]
    if v.size == 0: return (1e-5, 1.0)
    
    lo, hi = np.quantile(v, q)
    if positive:
        # Multiplicative padding for log scale
        factor = max((hi / max(lo, 1e-12)) ** pad, 1.05)
        return max(lo / factor, 1e-12), hi * factor
    else:
        span = hi - lo
        return lo - pad * span, hi + pad * span

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
