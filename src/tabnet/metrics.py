"""
Seismological evaluation metrics and residual extraction for TabNet models.
Computes log-space and physical-space metrics, per-period breakdowns, and residual frames.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .dataset import period_to_float


def evaluate_tabnet_predictions(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    periods: List[str],
    has_pga: bool = True,
    label: str = "Test Set",
) -> Dict[str, Any]:
    """
    Computes comprehensive seismological regression metrics in log10 and linear space.

    Parameters:
    - y_true_log: Ground truth targets in log10 space [N, D]
    - y_pred_log: Model predictions in log10 space [N, D]
    - periods: List of PSA period column strings
    - has_pga: Whether index 0 is PGA
    - label: Evaluation label printed to console

    Returns:
    - metrics_dict with overall, PGA, and PSA metrics
    """
    y_true_lin = 10.0 ** y_true_log
    y_pred_lin = 10.0 ** y_pred_log

    # Log-space metrics
    mse_total = float(mean_squared_error(y_true_log, y_pred_log))
    rmse_total = float(np.sqrt(mse_total))
    mae_total = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_total = float(r2_score(y_true_log, y_pred_log))
    bias_total = float(np.mean(y_pred_log - y_true_log))

    # Per-output R2
    r2_per_out = [float(r2_score(y_true_log[:, i], y_pred_log[:, i])) for i in range(y_true_log.shape[1])]

    psa_start = 1 if has_pga else 0
    psa_r2 = float(np.mean(r2_per_out[psa_start:]))
    psa_rmse = float(np.sqrt(mean_squared_error(y_true_log[:, psa_start:], y_pred_log[:, psa_start:])))
    psa_mae = float(mean_absolute_error(y_true_log[:, psa_start:], y_pred_log[:, psa_start:]))
    psa_bias = float(np.mean(y_pred_log[:, psa_start:] - y_true_log[:, psa_start:]))

    results = {
        'total_r2': r2_total,
        'total_rmse': rmse_total,
        'total_mae': mae_total,
        'total_bias': bias_total,
        'psa_r2': psa_r2,
        'psa_rmse': psa_rmse,
        'psa_mae': psa_mae,
        'psa_bias': psa_bias,
        'r2_per_output': r2_per_out,
    }

    if has_pga:
        pga_r2 = float(r2_score(y_true_log[:, 0], y_pred_log[:, 0]))
        pga_rmse = float(np.sqrt(mean_squared_error(y_true_log[:, 0], y_pred_log[:, 0])))
        pga_mae = float(mean_absolute_error(y_true_log[:, 0], y_pred_log[:, 0]))
        pga_bias = float(np.mean(y_pred_log[:, 0] - y_true_log[:, 0]))

        results['pga_r2'] = pga_r2
        results['pga_rmse'] = pga_rmse
        results['pga_mae'] = pga_mae
        results['pga_bias'] = pga_bias

    print(f"\n[{label} Evaluation]")
    print(f"Overall Log10  - R2: {r2_total:.4f} | RMSE: {rmse_total:.4f} | Bias: {bias_total:+.4f}")
    if has_pga:
        print(f"PGA Channel    - R2: {pga_r2:.4f} | RMSE: {pga_rmse:.4f} | Bias: {pga_bias:+.4f}")
    print(f"PSA ({len(periods)} periods) - R2: {psa_r2:.4f} | RMSE: {psa_rmse:.4f} | Bias: {psa_bias:+.4f}")

    return results


def compute_tabnet_residuals(
    df_eval: pd.DataFrame,
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    periods: List[str],
    has_pga: bool = True,
) -> pd.DataFrame:
    """
    Constructs a diagnostic residual DataFrame containing source/site features
    and residual errors: residual = log10(observed) - log10(predicted).
    """
    df_res = df_eval.copy()
    residuals = y_true_log - y_pred_log

    if has_pga:
        df_res['res_pga'] = residuals[:, 0]

    psa_start = 1 if has_pga else 0
    df_res['res_psa_mean'] = np.mean(residuals[:, psa_start:], axis=1)

    for idx, p in enumerate(periods):
        df_res[f'res_{p}'] = residuals[:, psa_start + idx]

    return df_res


def per_period_tabnet_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    periods: List[str],
    has_pga: bool = True,
) -> pd.DataFrame:
    """Computes a table of performance metrics broken down period by period."""
    psa_start = 1 if has_pga else 0
    records = []

    if has_pga:
        records.append({
            'period_label': 'PGA',
            'period_sec': 0.0,
            'r2': float(r2_score(y_true_log[:, 0], y_pred_log[:, 0])),
            'rmse': float(np.sqrt(mean_squared_error(y_true_log[:, 0], y_pred_log[:, 0]))),
            'mae': float(mean_absolute_error(y_true_log[:, 0], y_pred_log[:, 0])),
            'bias': float(np.mean(y_pred_log[:, 0] - y_true_log[:, 0])),
        })

    for idx, p in enumerate(periods):
        col_idx = psa_start + idx
        t_sec = period_to_float(p)
        records.append({
            'period_label': p,
            'period_sec': t_sec,
            'r2': float(r2_score(y_true_log[:, col_idx], y_pred_log[:, col_idx])),
            'rmse': float(np.sqrt(mean_squared_error(y_true_log[:, col_idx], y_pred_log[:, col_idx]))),
            'mae': float(mean_absolute_error(y_true_log[:, col_idx], y_pred_log[:, col_idx])),
            'bias': float(np.mean(y_pred_log[:, col_idx] - y_true_log[:, col_idx])),
        })

    return pd.DataFrame(records)
