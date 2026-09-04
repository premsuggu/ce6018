import numpy as np
from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
import kit

def main():
    data = load_evaluation_data()
    ev = data['ev']
    periods = data['periods']
    offset = data['offset']
    
    y_true_log = ev["y_true_log"]
    y_pred_log = ev["y_pred_log"]
    df_test = data['df_test']
    
    # Total sigma is standard deviation of residuals
    residuals = y_true_log - y_pred_log
    
    # Attempt decomposition if EQID is available
    if 'EQID' in df_test.columns:
        print("Decomposing sigma into inter-event (tau) and intra-event (phi) components...")
        total_sigma_all, tau_all, phi_all = kit.calculate_sigma_decomposition(residuals, df_test['EQID'].values)
    else:
        print("Warning: EQID not found in test set. Decomposition not possible.")
        total_sigma_all = np.std(residuals, axis=0, ddof=1)
        tau_all = np.zeros_like(total_sigma_all)
        phi_all = np.zeros_like(total_sigma_all)

    # We will slice to get only the period columns + PGA
    # The output format is typically [PGA, PGV, T1, T2...] or [PGA, T1, T2...]
    # Periods array corresponds to T1, T2...
    # So we want indices [0, offset, offset+1, ...]
    indices = [0] + list(range(offset, offset + len(periods)))
    
    sigma_plot = total_sigma_all[indices]
    tau_plot = tau_all[indices]
    phi_plot = phi_all[indices]
    
    # The periods array for plot_sigma_curves includes PGA as 0.0
    plot_periods = np.concatenate(([0.0], periods))
    
    kit.plot_sigma_curves(
        plot_periods, 
        sigma_plot, 
        tau_plot, 
        phi_plot, 
        f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} Total Sigma", 
        PLOTS_DIR / "sigma.png"
    )
    
    print("Sigma plots saved successfully.")

if __name__ == "__main__":
    main()
