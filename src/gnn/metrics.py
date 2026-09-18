"""
Evaluation metrics, residual computation, and 3-component sigma decomposition for GNN.
Reference: Cell 11, 21, 22, 26 of others/gnn/GNN.ipynb.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_gnn(
    model: nn.Module,
    loader: Any,
    norm_stats: Dict[str, torch.Tensor],
    device: Optional[torch.device] = None,
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Evaluates SeismicGNN on a given DataLoader in both log and natural units.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    model = model.to(device)

    y_mean = norm_stats['y_mean'].cpu().numpy()
    y_std = norm_stats['y_std'].cpu().numpy()
    y_pga_mean = norm_stats['y_pga_mean'].cpu().numpy()
    y_pga_std = norm_stats['y_pga_std'].cpu().numpy()

    all_psa_pred, all_psa_true = [], []
    all_pga_pred, all_pga_true = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            psa_pred_scaled, pga_pred_scaled = model(batch.x, batch.edge_index, batch.edge_attr)

            psa_pred_log = (psa_pred_scaled.cpu().numpy() * y_std) + y_mean
            pga_pred_log = (pga_pred_scaled.cpu().numpy() * y_pga_std) + y_pga_mean

            all_psa_pred.append(psa_pred_log)
            all_psa_true.append(batch.y_psa.cpu().numpy())
            all_pga_pred.append(pga_pred_log)
            all_pga_true.append(batch.y_pga.cpu().numpy())

    y_psa_pred = np.concatenate(all_psa_pred, axis=0)
    y_psa_true = np.concatenate(all_psa_true, axis=0)
    y_pga_pred = np.concatenate(all_pga_pred, axis=0)
    y_pga_true = np.concatenate(all_pga_true, axis=0)

    # Log-space metrics
    psa_rmse = float(np.sqrt(mean_squared_error(y_psa_true.flatten(), y_psa_pred.flatten())))
    psa_r2 = float(r2_score(y_psa_true.flatten(), y_psa_pred.flatten()))
    psa_mae = float(mean_absolute_error(y_psa_true.flatten(), y_psa_pred.flatten()))
    psa_bias = float(np.mean(y_psa_true - y_psa_pred))

    pga_rmse = float(np.sqrt(mean_squared_error(y_pga_true.flatten(), y_pga_pred.flatten())))
    pga_r2 = float(r2_score(y_pga_true.flatten(), y_pga_pred.flatten()))
    pga_mae = float(mean_absolute_error(y_pga_true.flatten(), y_pga_pred.flatten()))
    pga_bias = float(np.mean(y_pga_true - y_pga_pred))

    return {
        'PSA_RMSE': psa_rmse,
        'PSA_R2': psa_r2,
        'PSA_MAE': psa_mae,
        'PSA_BIAS': psa_bias,
        'PGA_RMSE': pga_rmse,
        'PGA_R2': pga_r2,
        'PGA_MAE': pga_mae,
        'PGA_BIAS': pga_bias,
        # Lowercase aliases for convenience
        'psa_rmse': psa_rmse,
        'psa_r2': psa_r2,
        'psa_mae': psa_mae,
        'psa_bias': psa_bias,
        'pga_rmse': pga_rmse,
        'pga_r2': pga_r2,
        'pga_mae': pga_mae,
        'pga_bias': pga_bias,
        'y_psa_true': y_psa_true,
        'y_psa_pred': y_psa_pred,
        'y_pga_true': y_pga_true,
        'y_pga_pred': y_pga_pred,
    }


def compute_residuals(
    model: nn.Module,
    loader: Any,
    norm_stats: Dict[str, torch.Tensor],
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Extracts station-level predictions and residuals (ln(true) - ln(pred)) with input metadata.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    model = model.to(device)

    y_mean = norm_stats['y_mean'].cpu().numpy()
    y_std = norm_stats['y_std'].cpu().numpy()
    y_pga_mean = norm_stats['y_pga_mean'].cpu().numpy()
    y_pga_std = norm_stats['y_pga_std'].cpu().numpy()

    records = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            psa_pred_scaled, pga_pred_scaled = model(batch.x, batch.edge_index, batch.edge_attr)

            psa_pred = (psa_pred_scaled.cpu().numpy() * y_std) + y_mean
            pga_pred = (pga_pred_scaled.cpu().numpy() * y_pga_std) + y_pga_mean
            psa_true = batch.y_psa.cpu().numpy()
            pga_true = batch.y_pga.cpu().numpy()

            x_np = batch.x.cpu().numpy()
            eq_ids = getattr(batch, 'eq_id', None)
            st_ids = getattr(batch, 'station_id', None)

            # Node-to-graph batch index mapping
            batch_indices = (
                batch.batch.cpu().numpy()
                if hasattr(batch, 'batch') and batch.batch is not None
                else np.zeros(len(x_np), dtype=int)
            )

            for i in range(len(x_np)):
                b_idx = batch_indices[i]
                eq_id_val = eq_ids[b_idx] if eq_ids is not None else -1
                st_id_val = st_ids[i] if st_ids is not None and len(st_ids) == len(x_np) else i

                records.append({
                    'EQID': eq_id_val,
                    'Station_ID': st_id_val,
                    'Rjb': x_np[i, 0],
                    'log_Rjb': x_np[i, 1],
                    'Vs30': x_np[i, 2],
                    'log_Vs30': x_np[i, 3],
                    'Mw': x_np[i, 4],
                    'fault_SS': x_np[i, 5],
                    'fault_RS': x_np[i, 6],
                    'fault_NM': x_np[i, 7],
                    'pga_true': pga_true[i, 0],
                    'pga_pred': pga_pred[i, 0],
                    'resid_pga': pga_true[i, 0] - pga_pred[i, 0],
                    'psa_true': psa_true[i],
                    'psa_pred': psa_pred[i],
                    'resid_psa': psa_true[i] - psa_pred[i],
                })

    return pd.DataFrame(records)


def decompose_sigma(
    residuals_df: pd.DataFrame,
    num_periods: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Computes 3-component standard deviation decomposition across periods:
    - tau (inter-event variability): std of event-mean residuals delta_B_e
    - phi (intra-event variability): std of within-event residuals delta_W_es
    - sigma_tot: sqrt(tau^2 + phi^2)
    """
    if num_periods is None:
        if len(residuals_df) > 0 and 'resid_psa' in residuals_df.columns:
            num_periods = len(residuals_df['resid_psa'].iloc[0])
        else:
            num_periods = 90

    eq_groups = residuals_df.groupby('EQID')

    # Collect per-event mean residuals (delta_B_e) across periods
    event_means_psa = []
    intra_residuals_psa = []

    for _, group in eq_groups:
        res_matrix = np.vstack(group['resid_psa'].values)  # [n_stations_in_event, num_periods]
        event_mean = np.mean(res_matrix, axis=0)           # [num_periods]
        event_means_psa.append(event_mean)
        intra_residuals_psa.append(res_matrix - event_mean)

    event_means_psa = np.vstack(event_means_psa)           # [num_events, num_periods]
    intra_residuals_psa = np.vstack(intra_residuals_psa)   # [total_stations, num_periods]

    tau_psa = np.std(event_means_psa, axis=0)
    phi_psa = np.std(intra_residuals_psa, axis=0)
    sigma_tot_psa = np.sqrt(tau_psa ** 2 + phi_psa ** 2)

    # Repeat for PGA
    event_means_pga = []
    intra_residuals_pga = []
    for _, group in eq_groups:
        res_pga = group['resid_pga'].values
        ev_mean_pga = np.mean(res_pga)
        event_means_pga.append(ev_mean_pga)
        intra_residuals_pga.append(res_pga - ev_mean_pga)

    event_means_pga = np.array(event_means_pga)
    intra_residuals_pga = np.concatenate(intra_residuals_pga)

    tau_pga = float(np.std(event_means_pga))
    phi_pga = float(np.std(intra_residuals_pga))
    sigma_tot_pga = float(np.sqrt(tau_pga ** 2 + phi_pga ** 2))

    decomp = {
        'period_idx': list(range(num_periods)),
        'tau': tau_psa,
        'phi': phi_psa,
        'sigma_tot': sigma_tot_psa,
        'tau_pga': tau_pga,
        'phi_pga': phi_pga,
        'sigma_tot_pga': sigma_tot_pga,
    }
    return pd.DataFrame({
        'period_idx': range(num_periods),
        'tau': tau_psa,
        'phi': phi_psa,
        'sigma_tot': sigma_tot_psa,
    }), {
        'tau_pga': tau_pga,
        'phi_pga': phi_pga,
        'sigma_tot_pga': sigma_tot_pga,
    }


def per_period_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    periods: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Computes RMSE, R², and Bias for each spectral period.
    """
    num_periods = y_true.shape[1]
    if periods is None:
        periods = [f"T{i}" for i in range(num_periods)]

    rows = []
    for i, p in enumerate(periods):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        rmse = np.sqrt(mean_squared_error(yt, yp))
        r2 = r2_score(yt, yp)
        bias = np.mean(yt - yp)
        mae = mean_absolute_error(yt, yp)
        rows.append({
            'period': p,
            'RMSE': float(rmse),
            'R2': float(r2),
            'Bias': float(bias),
            'MAE': float(mae),
        })
    return pd.DataFrame(rows)
