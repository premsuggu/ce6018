import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
try:
    from .config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    from . import kit
except ImportError:
    from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    import kit
import warnings

warnings.filterwarnings('ignore', category=FutureWarning, module='shap')

def main():
    data = load_evaluation_data()
    predict_fn = data['predict_fn']
    X_tr_scaled = data['X_tr_scaled']
    X_te_scaled = data['X_te_scaled']
    poly = data.get('poly')
    
    # Update feature names if polynomial features were used
    if poly:
        feature_names = poly.get_feature_names_out(data['input_cols'])
    else:
        feature_names = data['input_cols']
    
    bg_n = min(100, len(X_tr_scaled))
    eval_n = min(200, len(X_te_scaled))
    
    print(f"Running SHAP explainer with {bg_n} background samples and {eval_n} test samples...")
    explainer = shap.KernelExplainer(predict_fn, X_tr_scaled[:bg_n].astype('float32'))
    shap_values = explainer.shap_values(X_te_scaled[:eval_n].astype('float32'), nsamples=100)
    
    # Global Importance
    if isinstance(shap_values, list):
        # shap_values is (num_outputs, num_samples, num_features)
        # We want mean(|SHAP|) across outputs (axis 0) and samples (axis 1)
        importance = np.mean(np.abs(shap_values), axis=(0, 1))
    else:
        # shap_values is (num_samples, num_features, num_outputs) or (num_samples, num_features)
        importance = np.mean(np.abs(shap_values), axis=0)
        if importance.ndim > 1:
            importance = np.mean(importance, axis=1) # Average over outputs

    df_imp = pd.DataFrame({'feature': feature_names, 'importance': importance})
    kit.plot_importance_bar(df_imp, f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} Global Feature Importance", PLOTS_DIR / "global_importance.png")
    
    # Summary Plot for PGA (index 0)
    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values[:, :, 0] if shap_values.ndim == 3 else shap_values

    fig = plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, X_te_scaled[:eval_n], feature_names=feature_names, show=False)
    plt.title(f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} SHAP Summary: PGA")
    plt.tight_layout()
    kit.save(fig, PLOTS_DIR / "shap_summary_pga.png")
    
    # SHAP Plot for PGV (index 1) if available
    has_pgv = 'log10_pgv' in data['output_cols']
    can_slice_pgv = (isinstance(shap_values, list) and len(shap_values) > 1) or (not isinstance(shap_values, list) and getattr(shap_values, 'ndim', 0) == 3 and shap_values.shape[2] > 1)
    if has_pgv and can_slice_pgv:
        print(f"Generating SHAP plot for PGV...")
        if isinstance(shap_values, list):
            sv_pgv = shap_values[1]  # Second output is PGV
        else:
            sv_pgv = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values
        
        fig = plt.figure(figsize=(8, 5))
        shap.summary_plot(sv_pgv, X_te_scaled[:eval_n], feature_names=feature_names, show=False)
        plt.title(f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} SHAP Summary: PGV")
        plt.tight_layout()
        kit.save(fig, PLOTS_DIR / "shap_summary_pgv.png")
    
    print("SHAP and Importance plots saved successfully.")

if __name__ == "__main__":
    main()
