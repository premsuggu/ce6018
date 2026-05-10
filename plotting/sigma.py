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
    
    # Total sigma is standard deviation of residuals
    residuals = y_true_log - y_pred_log
    total_sigma = np.std(residuals, axis=0, ddof=1)
    
    # We will slice to get only the period columns + PGA
    # The output format is typically [PGA, PGV, T1, T2...] or [PGA, T1, T2...]
    # Periods array corresponds to T1, T2...
    # So we want indices [0, offset, offset+1, ...]
    indices = [0] + list(range(offset, offset + len(periods)))
    
    sigma_plot = total_sigma[indices]
    
    # For now, tau and phi are zeros (not decomposed)
    tau_plot = np.zeros_like(sigma_plot)
    phi_plot = np.zeros_like(sigma_plot)
    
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
