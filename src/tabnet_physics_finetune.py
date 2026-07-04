import copy
import json
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

_MODULE_DIR = Path(__file__).resolve().parent
_TABNET_DIR = _MODULE_DIR / "tabnet"
if str(_TABNET_DIR) not in sys.path:
    sys.path.append(str(_TABNET_DIR))

from tabnet_core import build_tabnet_regressor
from utils import DEVICE


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

CLASS_MEAN_VS30 = {"A": 1500.0, "B": 1067.7, "C": 523.1, "D": 254.6, "E": 150.0}
NEHRP_TO_INT = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}

MW_BIN_EDGES = [4.0, 5.0, 6.0, 7.0, 8.0]
MW_BIN_LABELS = ["4.0<Mw<5.0", "5.0<Mw<6.0", "6.0<Mw<7.0", "7.0<Mw<8.0"]
MW_BIN_COLORS = ["#58A6D6", "#F0B44C", "#38B48B", "#D58AB7"]
CURVE_MW_VALUES = [4.5, 5.5, 6.5, 7.5]
CURVE_COLORS = ["#262626", "#E66101", "#4DAF4A", "#CC79A7"]


def period_to_float(col):
    m = re.search(r"(\d+\.?\d*)", str(col))
    return float(m.group(1)) if m else None


def _safe_positive(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr) & (arr > 0)]


def _quantile_lims(values, q=(0.005, 0.995), positive=True, pad=0.08):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if positive:
        arr = arr[arr > 0]
    if arr.size == 0:
        return None
    lo, hi = np.quantile(arr, q)
    if np.isclose(lo, hi):
        delta = abs(lo) * 0.1 if lo != 0 else 1.0
        return max(lo - delta, 1e-12), hi + delta
    if positive:
        factor = max((hi / max(lo, 1e-12)) ** pad, 1.02)
        return max(lo / factor, 1e-12), hi * factor
    span = hi - lo
    return lo - pad * span, hi + pad * span


def scaled_to_log(y_scaled, scaler_obj):
    scale_t = torch.tensor(scaler_obj.scale_, dtype=torch.float32, device=y_scaled.device).unsqueeze(0)
    mean_t = torch.tensor(scaler_obj.mean_, dtype=torch.float32, device=y_scaled.device).unsqueeze(0)
    return y_scaled * scale_t + mean_t


def log_domain_mse_loss(y_scaled_pred, y_scaled_true, scaler_obj):
    y_pred_log = scaled_to_log(y_scaled_pred, scaler_obj)
    y_true_log = scaled_to_log(y_scaled_true, scaler_obj)
    return torch.mean((y_pred_log - y_true_log) ** 2)


def log_domain_anchor_loss(y_scaled_pred, y_scaled_ref):
    return torch.mean((y_scaled_pred - y_scaled_ref) ** 2)


def _scaled_model_output(model, x_raw, scaler_X):
    x_scaled = scaler_X.transform(np.asarray(x_raw, dtype=np.float32))
    x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
    out = model.network(x_t)
    return out[0] if isinstance(out, tuple) else out


def _batch_log_output(model, x_raw, scaler_X, scaler_y):
    y_scaled = _scaled_model_output(model, x_raw, scaler_X)
    return scaled_to_log(y_scaled, scaler_y)


def _physics_curve_penalty(curve, increasing=True):
    """Penalize a 1-D curve that violates monotonic/concavity expectations."""
    first_diff = curve[:, 1:] - curve[:, :-1]
    if increasing:
        monotonic = torch.relu(-first_diff)
        curvature = torch.relu((curve[:, 2:] - 2.0 * curve[:, 1:-1] + curve[:, :-2]))
    else:
        monotonic = torch.relu(first_diff)
        curvature = torch.relu(-(curve[:, 2:] - 2.0 * curve[:, 1:-1] + curve[:, :-2]))
    return torch.mean(monotonic ** 2) + torch.mean(curvature ** 2)


def physics_regularized_loss(
    model,
    x_raw_batch,
    scaler_X,
    scaler_y,
    sa_start_idx,
    physics_cfg,
):
    """
    Build a soft physics penalty from synthetic perturbations of the current batch.

    The distance branch enforces:
    - monotonic decrease with distance
    - slope that becomes less negative at larger distance

    The magnitude branch enforces:
    - monotonic increase with magnitude
    - saturation at higher magnitudes through a concavity penalty
    """
    if x_raw_batch.size == 0:
        return torch.tensor(0.0, dtype=torch.float32, device=DEVICE)

    seed = physics_cfg.get("seed", None)
    rng = np.random.default_rng(None if seed is None else int(seed))
    n_probe = int(min(len(x_raw_batch), physics_cfg.get("probe_samples", 24)))
    if n_probe < 3:
        return torch.tensor(0.0, dtype=torch.float32, device=DEVICE)

    idx = rng.choice(len(x_raw_batch), size=n_probe, replace=False)
    probe = np.asarray(x_raw_batch[idx], dtype=np.float32)

    # Distance probes: keep Mw/site fixed and nudge Rjb in log space.
    dist_mults = np.asarray(physics_cfg.get("dist_multipliers", [0.72, 1.0, 1.38]), dtype=np.float32)
    dist_mults = np.clip(dist_mults, 1.05e-1, None)
    dist_rows = []
    for row in probe:
        for mult in dist_mults:
            r = max(float(row[1]) * float(mult), 1e-3)
            new_row = row.copy()
            new_row[1] = r
            new_row[5] = np.log10(r)
            dist_rows.append(new_row)
    dist_rows = np.asarray(dist_rows, dtype=np.float32)
    dist_out = _batch_log_output(model, dist_rows, scaler_X, scaler_y)
    dist_out = dist_out[:, sa_start_idx:]
    dist_out = dist_out.view(n_probe, len(dist_mults), -1).permute(0, 2, 1)
    dist_penalty = _physics_curve_penalty(dist_out.reshape(-1, dist_out.shape[-1]), increasing=False)

    # Magnitude probes: keep distance/site fixed and nudge Mw.
    mag_steps = np.asarray(physics_cfg.get("mag_steps", [-0.35, 0.0, 0.35]), dtype=np.float32)
    mag_rows = []
    for row in probe:
        for step in mag_steps:
            new_row = row.copy()
            new_row[0] = row[0] + float(step)
            mag_rows.append(new_row)
    mag_rows = np.asarray(mag_rows, dtype=np.float32)
    mag_out = _batch_log_output(model, mag_rows, scaler_X, scaler_y)
    mag_out = mag_out[:, sa_start_idx:]
    mag_out = mag_out.view(n_probe, len(mag_steps), -1).permute(0, 2, 1)
    mag_penalty = _physics_curve_penalty(mag_out.reshape(-1, mag_out.shape[-1]), increasing=True)

    return float(physics_cfg.get("dist_weight", 1.0)) * dist_penalty + float(physics_cfg.get("mag_weight", 1.0)) * mag_penalty


def evaluate_predictions(y_true_scaled, y_pred_scaled, scaler_y, label):
    y_true_log = scaler_y.inverse_transform(y_true_scaled)
    y_pred_log = scaler_y.inverse_transform(y_pred_scaled)
    y_true_org = 10 ** y_true_log
    y_pred_org = 10 ** y_pred_log
    mae = mean_absolute_error(y_true_log, y_pred_log)
    mse = mean_squared_error(y_true_log, y_pred_log)
    rmse = float(np.sqrt(mse))
    r2_per_out = [float(r2_score(y_true_log[:, i], y_pred_log[:, i])) for i in range(y_true_log.shape[1])]
    r2 = float(np.mean(r2_per_out))
    mape = float(np.mean(np.abs((y_true_org - y_pred_org) / (y_true_org + 1e-12))) * 100)
    print(f"\n[{label}]")
    print(f"R2: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}%")
    return {
        "r2": r2,
        "mae": float(mae),
        "mse": float(mse),
        "rmse": rmse,
        "mape": mape,
        "r2_per_output": r2_per_out,
        "y_true_log": y_true_log,
        "y_pred_log": y_pred_log,
    }


def load_tabnet_model(model_zip, cfg, input_dim, output_dim):
    model = build_tabnet_regressor(cfg, input_dim, output_dim, verbose=0)
    model.load_model(str(model_zip))
    return model


def prepare_source_bundle(nga_path):
    nga_path = Path(nga_path)
    df_temp = pd.read_excel(nga_path, engine="calamine", nrows=0)
    period_cols = [c for c in df_temp.columns if c.startswith("T") and c.endswith("S") and period_to_float(c) <= 4.0]
    period_cols = sorted(period_cols, key=period_to_float)

    usecols = [
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "PGA (g)",
        "PGV (cm/sec)",
        "Preferred NEHRP Based on Vs30",
    ] + period_cols
    df = pd.read_excel(nga_path, engine="calamine", usecols=usecols)
    df["NEHRP_Class"] = df["Preferred NEHRP Based on Vs30"].astype(str).str.strip().str.upper().str[0]
    df["NEHRP_Class"] = df["NEHRP_Class"].where(df["NEHRP_Class"].isin(CLASS_MEAN_VS30), np.nan)
    df["NEHRP_Class_Encoded"] = df["NEHRP_Class"].map(NEHRP_TO_INT).astype("float32")
    df["Vs30_proxy"] = df["NEHRP_Class"].map(CLASS_MEAN_VS30).astype("float32")

    df = _clean_base_features(df, period_cols, is_nga=True)
    input_cols = [
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "NEHRP_Class_Encoded",
        "log10_Vs30_proxy",
        "log10_Rjb",
    ]
    output_cols = ["log10_PGA", "log10_PGV"] + [f"log10_{p}" for p in period_cols]
    splits = _make_splits(df, input_cols, output_cols)
    return {
        "df_clean": df,
        "period_cols": period_cols,
        "input_cols": input_cols,
        "output_cols": output_cols,
    }


def prepare_truncated_source_bundle(nga_path, him_path):
    nga_path = Path(nga_path)
    him_path = Path(him_path)
    
    nga_temp = pd.read_excel(nga_path, engine="calamine", nrows=0)
    nga_period_cols = [c for c in nga_temp.columns if c.startswith("T") and c.endswith("S") and period_to_float(c) <= 4.0]
    nga_period_cols = sorted(nga_period_cols, key=period_to_float)

    him_temp = pd.read_csv(him_path, nrows=0)
    him_period_cols = [c for c in him_temp.columns if c.startswith("T") and c.endswith("S") and period_to_float(c) <= 4.0]
    him_period_cols = sorted(him_period_cols, key=period_to_float)
    common_periods = sorted(set(nga_period_cols) & set(him_period_cols), key=period_to_float)

    usecols = [
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "PGA (g)",
        "Preferred NEHRP Based on Vs30",
    ] + common_periods
    df = pd.read_excel(nga_path, engine="calamine", usecols=usecols)
    df["NEHRP_Class"] = df["Preferred NEHRP Based on Vs30"].astype(str).str.strip().str.upper().str[0]
    df["NEHRP_Class"] = df["NEHRP_Class"].where(df["NEHRP_Class"].isin(CLASS_MEAN_VS30), np.nan)
    df["NEHRP_Class_Encoded"] = df["NEHRP_Class"].map(NEHRP_TO_INT).astype("float32")
    df["Vs30_proxy"] = df["NEHRP_Class"].map(CLASS_MEAN_VS30).astype("float32")

    df = _clean_base_features(df, common_periods, is_nga=True)
    input_cols = [
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "NEHRP_Class_Encoded",
        "log10_Vs30_proxy",
        "log10_Rjb",
    ]
    output_cols = ["log10_PGA"] + [f"log10_{p}" for p in common_periods]
    splits = _make_splits(df, input_cols, output_cols)
    return {
        "df_clean": df,
        "period_cols": common_periods,
        "input_cols": input_cols,
        "output_cols": output_cols,
        **splits,
    }


def prepare_transfer_bundle(nga_path, him_path):
    nga_path = Path(nga_path)
    him_path = Path(him_path)

    nga_temp = pd.read_excel(nga_path, engine="calamine", nrows=0)
    nga_period_cols = [c for c in nga_temp.columns if c.startswith("T") and c.endswith("S") and period_to_float(c) <= 4.0]
    nga_period_cols = sorted(nga_period_cols, key=period_to_float)

    him_temp = pd.read_csv(him_path, nrows=0)
    him_period_cols = [c for c in him_temp.columns if c.startswith("T") and c.endswith("S") and period_to_float(c) <= 4.0]
    him_period_cols = sorted(him_period_cols, key=period_to_float)
    common_periods = sorted(set(nga_period_cols) & set(him_period_cols), key=period_to_float)

    # Source-side scaling statistics are preserved for transfer learning.
    source = prepare_source_bundle(nga_path)

    him = pd.read_csv(him_path)
    him = him.rename(
        columns={
            "Magnitude": "Earthquake Magnitude",
            "Joyner_Boore_Rjb": "Joyner-Boore Dist. (km)",
            "PGA": "PGA (g)",
        }
    )
    if pd.api.types.is_numeric_dtype(him["Fault_Mechanisc"]):
        him["Mechanism Based on Rake Angle"] = him["Fault_Mechanisc"].astype("float32")
    else:
        him["Mechanism Based on Rake Angle"] = him["Fault_Mechanisc"].astype(str).str.lower().apply(_fault_to_mech_code)
    him["NEHRP_Class"] = him["Soil_site_class"].astype(str).str.strip().str.upper().str[0]
    him["NEHRP_Class"] = him["NEHRP_Class"].where(him["NEHRP_Class"].isin(CLASS_MEAN_VS30), np.nan)
    him["NEHRP_Class_Encoded"] = him["NEHRP_Class"].map(NEHRP_TO_INT).astype("float32")
    him["Vs30_proxy"] = him["NEHRP_Class"].map(CLASS_MEAN_VS30).astype("float32")

    him = _clean_base_features(him, common_periods, is_nga=False)
    him = him.rename(columns={p: p for p in common_periods})
    input_cols = source["input_cols"]
    output_cols = ["log10_PGA"] + [f"log10_{p}" for p in common_periods]

    X_tr, X_te, y_tr, y_te = train_test_split(
        him[input_cols].values.astype(np.float32),
        him[output_cols].values.astype(np.float32),
        test_size=0.15,
        random_state=RANDOM_SEED,
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=RANDOM_SEED
    )

    scaler_X = StandardScaler().fit(source["X_train_raw"])
    scaler_y = StandardScaler().fit(source["y_train_raw"][:, [source["output_cols"].index("log10_PGA")] + [source["output_cols"].index(f"log10_{p}") for p in common_periods]])

    return {
        "df_clean": him,
        "period_cols": common_periods,
        "input_cols": input_cols,
        "output_cols": output_cols,
        "X_train_raw": X_tr,
        "X_val_raw": X_val,
        "X_test_raw": X_te,
        "y_train_raw": y_tr,
        "y_val_raw": y_val,
        "y_test_raw": y_te,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "source_bundle": source,
    }


def _fault_to_mech_code(text):
    txt = str(text).lower()
    if "strike" in txt:
        return 0.0
    if "normal" in txt:
        return 1.0
    if "thrust" in txt or "reverse" in txt:
        return 2.0
    return 3.0


def _clean_base_features(df, periods, is_nga=False):
    df = df.copy()
    base_cols = [
        "Earthquake Magnitude",
        "Joyner-Boore Dist. (km)",
        "Mechanism Based on Rake Angle",
        "Vs30_proxy",
        "NEHRP_Class_Encoded",
        "PGA (g)",
    ] + list(periods)
    if is_nga and "PGV (cm/sec)" in df.columns:
        base_cols.append("PGV (cm/sec)")
    filter_cols = ["Joyner-Boore Dist. (km)", "Vs30_proxy", "PGA (g)"] + list(periods)
    if is_nga and "PGV (cm/sec)" in df.columns:
        filter_cols.append("PGV (cm/sec)")
    for col in filter_cols:
        if col in df.columns:
            df = df[df[col] > 0]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=base_cols).reset_index(drop=True)
    df["log10_Rjb"] = np.log10(df["Joyner-Boore Dist. (km)"])
    df["log10_Vs30_proxy"] = np.log10(df["Vs30_proxy"])
    df["log10_PGA"] = np.log10(df["PGA (g)"])
    if "PGV (cm/sec)" in df.columns:
        df["log10_PGV"] = np.log10(df["PGV (cm/sec)"])
    for p in periods:
        df[f"log10_{p}"] = np.log10(df[p])
    log_cols = ["log10_Rjb", "log10_Vs30_proxy", "log10_PGA"] + [f"log10_{p}" for p in periods]
    if "log10_PGV" in df.columns:
        log_cols.append("log10_PGV")
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=log_cols).reset_index(drop=True)


def _make_splits(df, input_cols, output_cols):
    X = df[input_cols].values.astype(np.float32)
    y = df[output_cols].values.astype(np.float32)
    idx = np.arange(len(X))
    X_tr_f, X_te, y_tr_f, y_te, idx_tr_f, idx_te = train_test_split(
        X, y, idx, test_size=0.15, random_state=RANDOM_SEED
    )
    X_tr, X_val, y_tr, y_val, idx_tr, idx_val = train_test_split(
        X_tr_f, y_tr_f, idx_tr_f, test_size=0.15, random_state=RANDOM_SEED
    )
    scaler_X = StandardScaler().fit(X_tr)
    scaler_y = StandardScaler().fit(y_tr)
    return {
        "X_train_raw": X_tr,
        "X_val_raw": X_val,
        "X_test_raw": X_te,
        "y_train_raw": y_tr,
        "y_val_raw": y_val,
        "y_test_raw": y_te,
        "idx_train": idx_tr,
        "idx_val": idx_val,
        "idx_test": idx_te,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
    }


def transform_bundle(bundle):
    scaler_X, scaler_y = bundle["scaler_X"], bundle["scaler_y"]
    out = dict(bundle)
    for split in ["train", "val", "test"]:
        out[f"X_{split}_scaled"] = scaler_X.transform(bundle[f"X_{split}_raw"])
        out[f"y_{split}_scaled"] = scaler_y.transform(bundle[f"y_{split}_raw"])
    return out


def probe_model_loss(model, X_raw, y_raw, scaler_X, scaler_y, sa_start_idx):
    x_scaled = scaler_X.transform(X_raw.astype(np.float32))
    x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(scaler_y.transform(y_raw.astype(np.float32)), dtype=torch.float32, device=DEVICE)
    out = model.network(x_t)
    yp = out[0] if isinstance(out, tuple) else out
    return float(log_domain_mse_loss(yp, y_t, scaler_y).item())


def _freeze_last_n_tensors(model, n):
    params = list(model.network.parameters())
    for p in params:
        p.requires_grad = False
    if n == "all":
        for p in params:
            p.requires_grad = True
        return
    n = int(n)
    for p in params[-min(n, len(params)):]:
        p.requires_grad = True


def train_with_physics(
    model,
    base_model,
    bundle,
    cfg,
    physics_cfg,
    sa_start_idx,
    artifact_dir,
    plot_callback=None,
    plot_every=5,
):
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = artifact_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    _freeze_last_n_tensors(model, cfg["unfreeze_tensors"])
    trainable = [p for p in model.network.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable, lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0)))
    scheduler = (
        optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(cfg.get("scheduler_factor", 0.6)),
            patience=int(cfg.get("scheduler_patience", 10)),
            min_lr=float(cfg.get("scheduler_min_lr", 1e-6)),
            threshold=float(cfg.get("scheduler_threshold", 1e-4)),
        )
        if cfg.get("use_scheduler", True)
        else None
    )

    ds = TensorDataset(
        torch.tensor(bundle["X_train_raw"], dtype=torch.float32),
        torch.tensor(bundle["y_train_raw"], dtype=torch.float32),
    )
    dl = DataLoader(ds, batch_size=int(cfg["batch_size"]), shuffle=True, drop_last=False)

    best_score = float("inf")
    best_state = copy.deepcopy(model.network.state_dict())
    best_metrics = None
    wait = 0
    history = []

    for epoch in range(int(cfg["max_epochs"])):
        model.network.train()
        base_model.network.eval()

        for xb_raw, yb_raw in dl:
            if xb_raw.size(0) < 3:
                continue
            xb_raw = xb_raw.numpy()
            yb_raw = yb_raw.numpy()
            x_scaled = bundle["scaler_X"].transform(xb_raw)
            y_scaled = bundle["scaler_y"].transform(yb_raw)
            x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
            y_t = torch.tensor(y_scaled, dtype=torch.float32, device=DEVICE)

            optimizer.zero_grad()
            out = model.network(x_t)
            yp = out[0] if isinstance(out, tuple) else out
            data_loss = log_domain_mse_loss(yp, y_t, bundle["scaler_y"])

            with torch.no_grad():
                base_out = base_model.network(x_t)
                yref = base_out[0] if isinstance(base_out, tuple) else base_out
            anchor_loss = log_domain_anchor_loss(yp, yref)

            phys_loss = physics_regularized_loss(
                model,
                xb_raw,
                bundle["scaler_X"],
                bundle["scaler_y"],
                sa_start_idx=sa_start_idx,
                physics_cfg=physics_cfg,
            )

            loss = data_loss
            loss = loss + float(cfg.get("anchor_lambda", 0.0)) * anchor_loss
            loss = loss + float(cfg.get("physics_lambda", 0.0)) * phys_loss

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN or Inf detected during training.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

        metrics = evaluate_bundle(model, bundle, sa_start_idx=sa_start_idx)
        scheduler.step(metrics["selection_loss"])
        history.append(metrics)

        if (epoch + 1) == 1 or (epoch + 1) == int(cfg["max_epochs"]) or (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:03d} | val_loss={metrics['selection_loss']:.6f} | "
                f"data={metrics['data_loss']:.6f} | phys={metrics['physics_loss']:.6f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

        if metrics["selection_loss"] < best_score - 1e-6:
            best_score = metrics["selection_loss"]
            best_state = copy.deepcopy(model.network.state_dict())
            best_metrics = dict(metrics)
            best_metrics["epoch"] = epoch + 1
            wait = 0
            checkpoint_base = checkpoints / f"best_epoch_{epoch + 1:03d}"
            model.save_model(str(checkpoint_base))
        else:
            wait += 1

        if plot_callback is not None and ((epoch + 1) % int(plot_every) == 0 or epoch == 0 or metrics["selection_loss"] <= best_score + 1e-9):
            plot_callback(model, epoch + 1)

        if wait >= int(cfg.get("patience", 20)):
            print("Early stopping triggered.")
            break

    model.network.load_state_dict(best_state)

    # Compute and print final anchor loss on validation set
    x_val_scaled = bundle["scaler_X"].transform(bundle["X_val_raw"])
    x_t = torch.tensor(x_val_scaled, dtype=torch.float32, device=DEVICE)
    model.network.eval()
    base_model.network.eval()
    with torch.no_grad():
        out = model.network(x_t)
        base_out = base_model.network(x_t)
        yp = out[0] if isinstance(out, tuple) else out
        yref = base_out[0] if isinstance(base_out, tuple) else base_out
        final_anchor_loss = float(log_domain_anchor_loss(yp, yref).item())
    print(f"Final Validation Anchor Loss: {final_anchor_loss:.6f}")
    best_metrics["anchor_loss"] = final_anchor_loss

    return history, best_metrics


def evaluate_bundle(model, bundle, sa_start_idx):
    X_val = bundle["X_val_raw"]
    y_val = bundle["y_val_raw"]
    x_scaled = bundle["scaler_X"].transform(X_val)
    y_scaled = bundle["scaler_y"].transform(y_val)
    x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y_scaled, dtype=torch.float32, device=DEVICE)
    model.network.eval()
    with torch.no_grad():
        out = model.network(x_t)
        yp = out[0] if isinstance(out, tuple) else out
        data_loss = float(log_domain_mse_loss(yp, y_t, bundle["scaler_y"]).item())
        physics_loss = float(
            physics_regularized_loss(
                model,
                X_val[: min(len(X_val), 24)],
                bundle["scaler_X"],
                bundle["scaler_y"],
                sa_start_idx=sa_start_idx,
                physics_cfg={"probe_samples": min(len(X_val), 24)},
            ).item()
        )
        base_loss = float(log_domain_mse_loss(yp, y_t, bundle["scaler_y"]).item())
        selection_loss = data_loss + physics_loss
    return {
        "data_loss": data_loss,
        "physics_loss": physics_loss,
        "anchor_loss": 0.0,
        "base_loss": base_loss,
        "selection_loss": selection_loss,
    }


def make_predict_fn(model, scaler_X, scaler_y):
    def _predict(x_raw):
        x_scaled = scaler_X.transform(np.asarray(x_raw, dtype=np.float32))
        x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            out = model.network(x_t)
            yp = out[0] if isinstance(out, tuple) else out
        return scaler_y.inverse_transform(yp.cpu().numpy())

    return _predict


def _evaluate_panel_metrics(y_true_scaled, y_pred_scaled, scaler_y):
    y_true_log = scaler_y.inverse_transform(y_true_scaled)
    y_pred_log = scaler_y.inverse_transform(y_pred_scaled)
    return {
        "mse": float(mean_squared_error(y_true_log, y_pred_log)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "mae": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2": float(np.mean([r2_score(y_true_log[:, i], y_pred_log[:, i]) for i in range(y_true_log.shape[1])])),
    }


def build_focused_attenuation_frame(df_raw, period_cols, pga_col="PGA (g)"):
    specs = _build_att_specs(period_cols)
    out = pd.DataFrame(
        {
            "Earthquake Magnitude": pd.to_numeric(df_raw["Earthquake Magnitude"], errors="coerce"),
            "Joyner-Boore Dist. (km)": pd.to_numeric(df_raw["Joyner-Boore Dist. (km)"], errors="coerce"),
            "PGA (g)": pd.to_numeric(df_raw[pga_col], errors="coerce"),
        }
    )
    for spec in specs[1:]:
        out[spec["plot_col"]] = pd.to_numeric(df_raw[spec["plot_col"]], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out[(out["Joyner-Boore Dist. (km)"] > 0) & (out["PGA (g)"] > 0)]
    for spec in specs[1:]:
        out = out[out[spec["plot_col"]] > 0]
    return out.reset_index(drop=True), specs


def _build_att_specs(period_cols):
    focused_targets = [0.1, 1.0, 3.0]
    chosen = []
    for tp in focused_targets:
        vals = np.array([period_to_float(c) for c in period_cols], dtype=float)
        idx = int(np.argmin(np.abs(vals - float(tp))))
        chosen.append((tp, period_cols[idx], float(vals[idx]), idx))
    specs = [{"name": "PGA", "plot_col": "PGA (g)", "ylabel": "PGA, g", "title": "PGA", "output_idx": 0}]
    for tp, col, used_p, p_idx in chosen:
        specs.append(
            {
                "name": f"SA target={tp:.1f}s",
                "plot_col": col,
                "ylabel": f"SA ({used_p:.3f}s), g",
                "title": f"SA target={tp:.1f}s, used={used_p:.3f}s",
                "output_idx": None,
                "period_idx": p_idx,
                "src_col": col,
                "target_period": tp,
                "used_period": used_p,
            }
        )
    return specs


def _default_mechanism(df_clean):
    mech_vals = pd.to_numeric(df_clean["Mechanism Based on Rake Angle"], errors="coerce").dropna().values
    return float(np.median(mech_vals)) if mech_vals.size else 0.0


def _predict_ground_motion_vector(model, scaler_X, scaler_y, mw, rjb, mechanism, nehrp_class):
    vs30_proxy = float(CLASS_MEAN_VS30[str(nehrp_class).strip().upper()])
    nehrp_encoded = float(NEHRP_TO_INT[str(nehrp_class).strip().upper()])
    x_raw = np.array([[mw, rjb, mechanism, nehrp_encoded, np.log10(vs30_proxy), np.log10(rjb)]], dtype=np.float32)
    return 10 ** make_predict_fn(model, scaler_X, scaler_y)(x_raw)[0]


def _predict_direct_curve(model, scaler_X, scaler_y, output_idx, mw, rjb_grid, mechanism, nehrp_class):
    vals = [
        _predict_ground_motion_vector(model, scaler_X, scaler_y, mw, float(rjb), mechanism, nehrp_class)[output_idx]
        for rjb in rjb_grid
    ]
    return np.asarray(vals, dtype=float)



def _subplot_caption(ax, text, index, wrap=48):
    import textwrap
    ax.text(0.5, -0.16, textwrap.fill(f"({chr(97 + index)}) {text}", wrap), ha="center", va="top", transform=ax.transAxes, fontsize=12, fontweight="bold")


def plot_parametric_spectra(
    model,
    scaler_X,
    scaler_y,
    label,
    out_path,
    periods,
    sa_start_idx,
    mw=6.5,
    rjb=20.0,
    mechanism=0.0,
    nehrp_class="C",
):
    colors4 = ["#d62728", "#2ca02c", "#1f77b4", "#111111"]
    mech_colors = ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.suptitle(f"{label} Parametric Spectra", fontsize=16, fontweight="bold")
    periods = np.asarray([period_to_float(p) for p in periods], dtype=float)

    def _plot(ax, curves, caption, index):
        y_all = []
        for lab, y, color in curves:
            yy = np.where(np.isfinite(y) & (y > 0), y, np.nan)
            y_all.append(yy)
            ax.loglog(periods[: len(yy)], yy, linewidth=2.0, color=color, label=lab)
        valid_y = [v[np.isfinite(v)] for v in y_all if np.isfinite(v).any()]
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", frameon=True, framealpha=0.9, facecolor="white")
        _subplot_caption(ax, caption, index, wrap=48)
        if valid_y:
            ylim = _quantile_lims(np.concatenate(valid_y), positive=True)
            if ylim is not None:
                ax.set_ylim(*ylim)

    # Use representative curves generated from the trained model.
    rjb_vals = [5.0, 25.0, 50.0, 75.0]
    curves_a = [
        (f"R_jb={r:.0f} km", _predict_ground_motion_vector(model, scaler_X, scaler_y, mw, r, mechanism, nehrp_class)[sa_start_idx:], c)
        for r, c in zip(rjb_vals, colors4)
    ]
    curves_b = [
        (f"M_w={m:.1f}", _predict_ground_motion_vector(model, scaler_X, scaler_y, m, rjb, mechanism, nehrp_class)[sa_start_idx:], c)
        for m, c in zip([4.5, 5.5, 6.5, 7.5], colors4)
    ]
    curves_c = [
        (f"V_s30={CLASS_MEAN_VS30[cls]:.0f} m/s", _predict_ground_motion_vector(model, scaler_X, scaler_y, mw, rjb, mechanism, cls)[sa_start_idx:], c)
        for cls, c in zip(["E", "D", "C", "B"], colors4)
    ]
    curves_d = [
        (f"{lab} ({mv:.1f})", _predict_ground_motion_vector(model, scaler_X, scaler_y, mw, rjb, mv, nehrp_class)[sa_start_idx:], c)
        for lab, mv, c in zip(["Normal", "Strike", "Reverse", "Oblique"], [0.0, 1.0, 2.0, 3.0], mech_colors)
    ]

    _plot(axes[0, 0], curves_a, f"M_w={mw:.1f}, V_s30={CLASS_MEAN_VS30[nehrp_class]:.0f} m/s", 0)
    _plot(axes[0, 1], curves_b, f"R_jb={rjb:.0f} km, V_s30={CLASS_MEAN_VS30[nehrp_class]:.0f} m/s", 1)
    _plot(axes[1, 0], curves_c, f"M_w={mw:.1f}, R_jb={rjb:.0f} km", 2)
    _plot(axes[1, 1], curves_d, f"M_w={mw:.1f}, R_jb={rjb:.0f} km, V_s30={CLASS_MEAN_VS30[nehrp_class]:.0f} m/s", 3)
    fig.supxlabel("Period (s, log scale)", fontsize=14, fontweight="bold")
    fig.supylabel("PSA (g)", fontsize=14, fontweight="bold")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_focused_attenuation(
    scatter_df,
    model,
    scaler_X,
    scaler_y,
    sa_plot_specs,
    dataset_label,
    out_path,
    sa_start_idx,
    mechanism=None,
    nehrp_class="C",
    x_min=None,
    x_max=None,
):
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.4), constrained_layout=False)
    axes = axes.ravel()
    if mechanism is None:
        mechanism = 0.0
    scatter_handles, line_handles = [], []
    scatter_labels, line_labels = [], []

    specs = [
        {"name": "PGA", "plot_col": "PGA (g)", "ylabel": "PGA, g", "title": "PGA", "output_idx": 0}
    ] + sa_plot_specs

    for panel_idx, (ax, spec) in enumerate(zip(axes, specs)):
        col = spec["plot_col"]
        panel = scatter_df[["Earthquake Magnitude", "Joyner-Boore Dist. (km)", col]].copy()
        panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
        panel = panel[(panel["Joyner-Boore Dist. (km)"] > 0) & (panel[col] > 0)]
        if panel.empty:
            ax.text(0.5, 0.5, f"No valid data for {spec['name']}", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        x_limits = _quantile_lims(panel["Joyner-Boore Dist. (km)"], positive=True)
        if x_min is not None and x_max is not None:
            x_limits = (float(x_min), float(x_max))
        ax.set_xlim(*x_limits)
        visible = panel[(panel["Joyner-Boore Dist. (km)"] >= x_limits[0]) & (panel["Joyner-Boore Dist. (km)"] <= x_limits[1])]
        y_floor, y_ceiling = _quantile_lims(visible[col], positive=True)
        bins = pd.cut(panel["Earthquake Magnitude"], bins=MW_BIN_EDGES, labels=MW_BIN_LABELS, include_lowest=True, right=False)
        for lbl, c in zip(MW_BIN_LABELS, MW_BIN_COLORS):
            sel = panel[bins == lbl]
            if sel.empty:
                continue
            h = ax.scatter(sel["Joyner-Boore Dist. (km)"], sel[col], s=14, alpha=0.52, color=c, edgecolors="none")
            if lbl not in scatter_labels:
                scatter_handles.append(h)
                scatter_labels.append(lbl)
        rjb_grid = np.geomspace(x_limits[0], x_limits[1], 240)
        y_curves = []
        if spec.get("output_idx") is not None:
            output_idx = spec["output_idx"]
        elif spec.get("idx") is not None:
            output_idx = spec["idx"]
        elif spec.get("period_idx") is not None:
            output_idx = int(sa_start_idx + spec["period_idx"])
        else:
            if panel_idx == 0:
                output_idx = 0
            else:
                output_idx = int(sa_start_idx + panel_idx - 1)

        for mw in CURVE_MW_VALUES:
            raw = _predict_direct_curve(model, scaler_X, scaler_y, output_idx, mw, rjb_grid, mechanism, nehrp_class)
            y_curves.append(raw)
        
        for mw, c, y_curve in zip(CURVE_MW_VALUES, CURVE_COLORS, y_curves):
            # Mask out non-positive values to prevent log scale errors
            valid_y = np.where(np.isfinite(y_curve) & (y_curve > 0), y_curve, np.nan)
            line = ax.plot(rjb_grid, valid_y, color=c, linewidth=2.1)[0]
            label = f"Mw={mw:.1f}"
            if label not in line_labels:
                line_handles.append(line)
                line_labels.append(label)
        ylim = _quantile_lims(np.concatenate([visible[col].values] + [np.asarray(v, dtype=float).ravel() for v in y_curves]), positive=True)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.18)
        ax.set_xlabel("")
        ax.set_ylabel("")
        _subplot_caption(ax, spec["title"], panel_idx, wrap=44)

    handles = scatter_handles + line_handles
    labels = scatter_labels + line_labels
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=12)
    fig.suptitle(f"Focused attenuation plots ({dataset_label})", fontsize=17, fontweight="bold", y=0.985)
    fig.supxlabel("R_JB, km (log scale)", fontsize=16, fontweight="bold", y=0.09)
    fig.supylabel("Ground motion intensity (g, log scale)", fontsize=16, fontweight="bold", x=0.015)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.22, wspace=0.23, hspace=0.48)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_metrics_json(path, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
