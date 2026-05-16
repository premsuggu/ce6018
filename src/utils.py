import os
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -----------------------------
# Configuration & Constants
# -----------------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# Scaling & Loss Utilities
# -----------------------------

def scaled_to_log(y_scaled, scaler_obj):
    """Converts scaled predictions back to log10 domain using a StandardScaler's parameters."""
    scale_t = torch.tensor(scaler_obj.scale_, dtype=torch.float32, device=y_scaled.device).unsqueeze(0)
    mean_t = torch.tensor(scaler_obj.mean_, dtype=torch.float32, device=y_scaled.device).unsqueeze(0)
    return y_scaled * scale_t + mean_t

def log_domain_mse_loss(y_scaled_pred, y_scaled_true, scaler_obj):
    """Calculates MSE in the log10 domain."""
    y_pred_log = scaled_to_log(y_scaled_pred, scaler_obj)
    y_true_log = scaled_to_log(y_scaled_true, scaler_obj)
    return torch.mean((y_pred_log - y_true_log) ** 2)

def spectral_smoothness_penalty_from_scaled(y_scaled_pred, scaler_obj, sa_start_idx):
    """Calculates second-order difference penalty for spectral smoothness in log10 domain."""
    y_log = scaled_to_log(y_scaled_pred, scaler_obj)
    sa_log = y_log[:, sa_start_idx:]
    if sa_log.shape[1] < 3:
        return torch.tensor(0.0, dtype=torch.float32, device=y_scaled_pred.device)
    # Penalize curvature (second derivative)
    second_diff = sa_log[:, 2:] - 2.0 * sa_log[:, 1:-1] + sa_log[:, :-2]
    return torch.mean(second_diff ** 2)

# -----------------------------
# Evaluation Utilities
# -----------------------------

def evaluate_predictions(y_true_scaled, y_pred_scaled, cur_scaler, label):
    """Computes and prints physical-domain metrics (R2, MAE, RMSE, MAPE)."""
    y_true_log = cur_scaler.inverse_transform(y_true_scaled)
    y_pred_log = cur_scaler.inverse_transform(y_pred_scaled)
    y_true_org = 10 ** y_true_log
    y_pred_org = 10 ** y_pred_log

    mae = mean_absolute_error(y_true_log, y_pred_log)
    mse = mean_squared_error(y_true_log, y_pred_log)
    rmse = float(np.sqrt(mse))
    
    # Use standard Coefficient of Determination (R2) without clipping.
    # This correctly penalizes bias and scaling errors.
    r2_per_out = [float(r2_score(y_true_log[:, i], y_pred_log[:, i])) for i in range(y_true_log.shape[1])]
    r2 = np.mean(r2_per_out)
    
    mape = float(np.mean(np.abs((y_true_org - y_pred_org) / (y_true_org + 1e-12))) * 100)

    print(f"\n[{label}]")
    print(f"R2: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}%")

    return {
        'r2': float(r2),
        'mae': float(mae),
        'rmse': float(rmse),
        'mape': float(mape),
        'r2_per_output': r2_per_out,
        'y_true_log': y_true_log,
        'y_pred_log': y_pred_log,
    }
