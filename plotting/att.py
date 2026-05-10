import pandas as pd
from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
import kit

def _nearest_period_col(period_cols, target):
    def pfloat(c): return float(c[1:-1])
    diffs = [(c, abs(pfloat(c) - target)) for c in period_cols]
    best_c = min(diffs, key=lambda x: x[1])[0]
    return best_c, pfloat(best_c)

def main():
    data = load_evaluation_data()
    df_clean = data['df_clean']
    
    FOCUSED_TARGET_PERIODS = [0.2, 1.0, 3.0]
    period_cols = [c for c in df_clean.columns if c.startswith('T') and c.endswith('S')]
    
    chosen = []
    for tp in FOCUSED_TARGET_PERIODS:
        col, used_p = _nearest_period_col(period_cols, tp)
        chosen.append((tp, col, used_p))

    out = pd.DataFrame({
        'Earthquake Magnitude': pd.to_numeric(df_clean['Earthquake Magnitude'], errors='coerce'),
        'Joyner-Boore Dist. (km)': pd.to_numeric(df_clean['Joyner-Boore Dist. (km)'], errors='coerce'),
        'PGA (g)': pd.to_numeric(df_clean['PGA (g)'], errors='coerce'),
    })

    sa_plot_specs = []
    for tp, col, used_p in chosen:
        plot_col = f'SA_target_{tp:.1f}s'
        out[plot_col] = pd.to_numeric(df_clean[col], errors='coerce')
        sa_plot_specs.append({
            'target_period': tp,
            'used_period': used_p,
            'src_col': col,
            'plot_col': plot_col,
            'ylabel': f'SA ({used_p:.3f}s), g',
            'title': f'SA target={tp:.1f}s, used={used_p:.3f}s',
        })
        
    specs = [
        {'name': 'PGA', 'plot_col': 'PGA (g)', 'ylabel': 'PGA, g', 'title': 'PGA'},
        sa_plot_specs[0],
        sa_plot_specs[1],
        sa_plot_specs[2],
    ]
    
    kit.plot_focused_attenuation(out, specs, f"{DATASET_TYPE.upper()}", PLOTS_DIR / "attenuation.png")
    
    print("Attenuation plots saved successfully.")

if __name__ == "__main__":
    main()
