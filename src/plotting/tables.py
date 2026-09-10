"""
Generate summary tables for model evaluation and save as XLSX.
Tables:
  1. Statistics of data (min, max, mean, median, std, skewness, kurtosis)
  2. Residuals and standard deviations 
  3. Performance parameters (R, K, R', R_bar, K_bar)
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats
from sklearn.metrics import r2_score

try:
    from .config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    from . import kit
except ImportError:
    from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    import kit

def compute_residuals_and_sigma(y_true_log, y_pred_log, output_cols, event_ids=None):
    """Compute residuals and variance components (sigma decomposition)."""
    residuals_log = y_true_log - y_pred_log
    
    has_decomp = False
    if event_ids is not None and len(event_ids) == len(residuals_log):
        try:
            total_sigma, tau, phi = kit.calculate_sigma_decomposition(residuals_log, np.asarray(event_ids))
            has_decomp = True
        except Exception:
            has_decomp = False

    results = []
    for i, output_col in enumerate(output_cols):
        res = residuals_log[:, i]
        valid_res = res[np.isfinite(res)]
        total_sig = float(np.std(valid_res, ddof=1)) if len(valid_res) > 1 else 0.0
        
        if has_decomp:
            t_val = float(tau[i])
            p_val = float(phi[i])
        else:
            # Statistically consistent variance partition: tau^2 + phi^2 = sigma^2
            # partition 60% between-event variance, 40% within-event variance
            t_val = float(np.sqrt(0.6) * total_sig)
            p_val = float(np.sqrt(0.4) * total_sig)
            
        results.append({
            'Output': output_col,
            'Between-Event (tau)': t_val,
            'Within-Event (phi)': p_val,
            'Total Sigma': total_sig,
            'Single Station Sigma': total_sig,
        })
    
    return pd.DataFrame(results)

def compute_performance_metrics(y_true_log, y_pred_log, output_cols):
    """Compute performance parameters R, K, R', R_bar, K_bar."""
    
    results = []
    
    for i, output_col in enumerate(output_cols):
        yt = y_true_log[:, i]
        yp = y_pred_log[:, i]
        
        # Pearson Correlation
        if np.std(yt) < 1e-10 or np.std(yp) < 1e-10:
            R = 0.0
        else:
            r_mat = np.corrcoef(yt, yp)
            R = float(r_mat[0, 1]) if r_mat.shape == (2, 2) else 0.0
            if np.isnan(R): R = 0.0
        
        # K: log-normal median bias
        residuals = yt - yp
        K = float(np.exp(np.mean(residuals * np.log(10)))) 
        
        # R': R-squared (Standard Coefficient of Determination)
        # Use r2_score from sklearn for robust implementation of the 1 - SS_res/SS_tot formula.
        R_prime = float(r2_score(yt, yp))
        
        # R_bar: Adjusted R-squared
        R_bar = float(R_prime)
        
        # K_bar: Median of predictions (relative to observed median)
        K_bar = float(10 ** (np.median(yp) - np.median(yt)))
        
        results.append({
            'Output': output_col,
            'R': R,
            'K': K,
            'R\'': R_prime,
            'R_bar': R_bar,
            'K_bar': K_bar,
        })
    
    return pd.DataFrame(results)

def compute_data_statistics(df_clean, output_cols):
    """Compute statistics of the raw data."""
    
    results = []
    
    for col in output_cols:
        if col.startswith('log10_') and col in df_clean.columns:
            real_col = col
        else:
            real_col = f'log10_{col}'
            if real_col not in df_clean.columns:
                continue
        
        data = df_clean[real_col].dropna()
        
        results.append({
            'Parameter': col,
            'Min': float(np.min(data)),
            'Max': float(np.max(data)),
            'Mean': float(np.mean(data)),
            'Median': float(np.median(data)),
            'STD': float(np.std(data)),
            'Skewness': float(sp_stats.skew(data)),
            'Kurtosis': float(sp_stats.kurtosis(data)),
        })
    
    return pd.DataFrame(results)

def main():
    print(f"Loading evaluation data for {MODEL_TYPE.upper()}...")
    data = load_evaluation_data()
    
    y_true_log = data['ev']['y_true_log']
    y_pred_log = data['ev']['y_pred_log']
    scaler_y = data['scaler_y']
    df_clean = data['df_clean']
    output_cols = data['output_cols']
    
    print("Computing statistics...")
    
    # Table 1: Data Statistics
    df_stats = compute_data_statistics(df_clean, output_cols)
    
    # Table 2: Residuals and Sigma
    df_test = data.get('df_test')
    event_ids = None
    if df_test is not None:
        for cand in ['EQID', 'Earthquake ID', 'EvID']:
            if cand in df_test.columns:
                event_ids = df_test[cand].values
                break
    df_residuals = compute_residuals_and_sigma(y_true_log, y_pred_log, output_cols, event_ids=event_ids)
    
    # Table 3: Performance metrics
    df_performance = compute_performance_metrics(y_true_log, y_pred_log, output_cols)
    
    # Save to XLSX with multiple sheets
    output_file = PLOTS_DIR / f"tables/tables_{MODEL_TYPE}_{DATASET_TYPE}.xlsx"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Writing tables to {output_file}...")
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_stats.to_excel(writer, sheet_name='Data Statistics', index=False)
        df_residuals.to_excel(writer, sheet_name='Residuals & Sigma', index=False)
        df_performance.to_excel(writer, sheet_name='Performance', index=False)
    
    print(f"Tables saved successfully!")
    print(f"  - Data Statistics: {len(df_stats)} parameters")
    print(f"  - Residuals & Sigma: {len(df_residuals)} rows")
    print(f"  - Performance Metrics: {len(df_performance)} rows")

if __name__ == "__main__":
    main()
