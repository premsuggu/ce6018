import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_loader import load_nga_data, load_him_data, get_train_val_test_split, CLASS_MEAN_VS30, NEHRP_TO_INT
from utils import DEVICE

# ==========================================
# 1. CONFIGURATION
# ==========================================
ACTIVE_MODEL_PATH = 'results\models\\bnn\\bnn_model.pt'
MODEL_TYPE = 'bnn'  # 'tabnet', 'ann', 'lstm', 'cgan', etc.
DATASET_TYPE = 'nga'   # 'nga' (Source) or 'him' (Transfer)

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

XCOLS = [
    "Earthquake Magnitude", "Joyner-Boore Dist. (km)", "Mechanism Based on Rake Angle",
    "NEHRP_Class_Encoded", "log10_Vs30_proxy", "log10_Rjb"
]

def pfloat(col): return float(col[1:-1])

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

def _mechanism_label(mech):
    m = float(mech)
    if -135.0 <= m <= -45.0: return 'Normal'
    if 45.0 <= m <= 135.0: return 'Thrust'
    if m == 1: return 'Normal'
    if m == 2: return 'Thrust'
    return 'Strike slip'

def _eda_frame(df, is_source=False):
    out = df.copy()
    out["Magnitude_for_EDA"] = pd.to_numeric(out["Earthquake Magnitude"], errors="coerce")
    out["Rjb_for_EDA"] = pd.to_numeric(out["Joyner-Boore Dist. (km)"], errors="coerce")
    out["Vs30_for_EDA"] = pd.to_numeric(out["Vs30_proxy"], errors="coerce")
    out["Depth_for_EDA"] = pd.to_numeric(out["Depth (km)"], errors="coerce")
    out["Mechanism_Class"] = out["Mechanism Based on Rake Angle"].apply(_mechanism_label)
    valid = out["NEHRP_Class"].isin(CLASS_MEAN_VS30)
    return out[valid].dropna(subset=["Magnitude_for_EDA", "Rjb_for_EDA", "Depth_for_EDA", "Vs30_for_EDA"])

def load_evaluation_data():
    """Loads dataset, model, and generates predictions based on config."""
    print(f"--- Loading Configuration ---")
    print(f"Model Path : {ACTIVE_MODEL_PATH}")
    print(f"Model Type : {MODEL_TYPE}")
    print(f"Dataset    : {DATASET_TYPE}")

    if not os.path.exists(ACTIVE_MODEL_PATH):
        raise FileNotFoundError(f"Error: Model not found at {ACTIVE_MODEL_PATH}")

    if DATASET_TYPE == 'nga':
        df_clean, period_cols = load_nga_data()
        output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in period_cols]
        has_pgv = True
        offset = 2
        periods = np.array([pfloat(p) for p in period_cols])
    elif DATASET_TYPE == 'him':
        nga_clean, nga_period_cols = load_nga_data()
        source_output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]
        X_src = nga_clean[XCOLS].values
        y_src = nga_clean[source_output_cols].values
        X_src_tr, _, _, y_src_tr, _, _, _, _, _ = get_train_val_test_split(X_src, y_src)
        
        df_clean, common_periods, target_indices_to_keep, _ = load_him_data()
        output_cols = ['log10_PGA'] + [f'log10_{p}' for p in common_periods]
        has_pgv = False
        offset = 1
        periods = np.array([pfloat(p) for p in common_periods])
    else:
        raise ValueError(f"Unknown DATASET_TYPE: {DATASET_TYPE}")

    X = df_clean[XCOLS].values
    y = df_clean[output_cols].values
    
    # Needs entire train set for background SHAP values sometimes, but we'll return splits
    X_tr, X_val, X_te, y_tr, y_val, y_te, idx_tr, idx_val, idx_te = get_train_val_test_split(X, y)
    df_test = df_clean.iloc[idx_te].reset_index(drop=True)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    if DATASET_TYPE == 'nga':
        scaler_X.fit(X_tr)
        scaler_y.fit(y_tr)
    else:
        scaler_X.fit(X_src_tr)
        scaler_y.fit(y_src_tr[:, target_indices_to_keep])

    X_te_scaled = scaler_X.transform(X_te)
    y_te_scaled = scaler_y.transform(y_te)
    X_tr_scaled = scaler_X.transform(X_tr) # Needed for SHAP background

    print("Loading model and generating predictions...")
    if MODEL_TYPE == 'tabnet':
        from pytorch_tabnet.tab_model import TabNetRegressor
        model = TabNetRegressor(device_name="cuda" if torch.cuda.is_available() else "cpu", verbose=0)
        model.load_model(ACTIVE_MODEL_PATH)
        
        def predict_fn(x_scaled):
            return model.predict(x_scaled.astype(np.float32))

    elif MODEL_TYPE == 'ann':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from ann import ANNRegressor
        model = ANNRegressor(len(XCOLS), len(output_cols), [512, 256, 128], 0.1).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'lstm':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from lstm import LSTMRegressor, LSTM_CONFIG
        static_dim = 2 if DATASET_TYPE == 'nga' else 1
        seq_len = len(output_cols) - static_dim
        model = LSTMRegressor(len(XCOLS), static_dim, seq_len, LSTM_CONFIG).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'gan':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from gan import Generator, GAN_CONFIG
        model = Generator(len(XCOLS), GAN_CONFIG['noise_dim'], len(output_cols), GAN_CONFIG['g_hidden_dims']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['netG_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
                z = torch.randn(x_t.size(0), GAN_CONFIG['noise_dim'], device=DEVICE)
                return model(x_t, z).cpu().numpy()
    elif MODEL_TYPE == 'bnn':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from bnn import BNNRegressor, BNN_CONFIG
        model = BNNRegressor(len(XCOLS), len(output_cols), BNN_CONFIG['hidden_dims'], BNN_CONFIG['dropout']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    else:
        raise NotImplementedError(f"Model loading logic not implemented for MODEL_TYPE='{MODEL_TYPE}'")

    y_pred_scaled = predict_fn(X_te_scaled)
    ev = eval_scaled(y_te_scaled, y_pred_scaled, scaler_y, f"{MODEL_TYPE.upper()} - {DATASET_TYPE.upper()}")

    return {
        'model': model,
        'predict_fn': predict_fn,
        'ev': ev,
        'periods': periods,
        'offset': offset,
        'has_pgv': has_pgv,
        'df_clean': df_clean,
        'df_test': df_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'X_tr_scaled': X_tr_scaled,
        'X_te_scaled': X_te_scaled,
        'y_te_scaled': y_te_scaled,
        'output_cols': output_cols
    }
