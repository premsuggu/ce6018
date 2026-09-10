from pathlib import Path
try:
    from .config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR, _eda_frame
    from . import kit
except ImportError:
    from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR, _eda_frame
    import kit

def main():
    data = load_evaluation_data()
    df_clean = data['df_clean']
    
    # 1. EDA Panel
    df_eda = _eda_frame(df_clean, is_source=(DATASET_TYPE=='nga'))
    kit.eda_panel(df_eda, f"Dataset: {DATASET_TYPE.upper()}", PLOTS_DIR / "eda_panel.png")
    kit.mr_scatter(df_eda, f"Dataset: {DATASET_TYPE.upper()}", PLOTS_DIR / "mr_scatter.png")
    
    print("EDA plots saved successfully.")

if __name__ == "__main__":
    main()
