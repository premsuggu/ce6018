import numpy as np
try:
    from .config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    from . import kit
except ImportError:
    from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    import kit

def main():
    data = load_evaluation_data()
    ev = data['ev']
    periods = data['periods']
    offset = data['offset']
    df_test = data['df_test']
    
    # 3. Residuals (PGA & SA 1.0s)
    sa1_idx = offset + int(np.argmin(abs(periods - 1.0)))
    kit.resid_plot(df_test, ev["y_true_log"][:, [0, sa1_idx]], ev["y_pred_log"][:, [0, sa1_idx]], 
                   ["PGA", "SA 1.000s"], f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} Residuals", PLOTS_DIR / "residuals.png")
    
    print("Residual plots saved successfully.")

if __name__ == "__main__":
    main()
