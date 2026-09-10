import re
import numpy as np
import pandas as pd
try:
    from .config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    from . import kit
except ImportError:
    from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR
    import kit

def _nearest_period_col(period_cols, target):
    def pfloat(c):
        m = re.search(r"(\d+\.?\d*)", str(c))
        return float(m.group(1)) if m else float(c)
    diffs = [(c, abs(pfloat(c) - target)) for c in period_cols]
    best_c = min(diffs, key=lambda x: x[1])[0]
    return best_c, pfloat(best_c)

def main():
    data = load_evaluation_data()
    df_clean = data['df_clean']
    
    FOCUSED_TARGET_PERIODS = [0.2, 1.0, 3.0]
    period_cols = [c for c in df_clean.columns if c.startswith('sa_') or (c.startswith('T') and c.endswith('S'))]
    if not period_cols:
        period_cols = [f'sa_{p:.3f}' for p in data.get('periods', []) if f'sa_{p:.3f}' in df_clean.columns]
    
    chosen = []
    for tp in FOCUSED_TARGET_PERIODS:
        col, used_p = _nearest_period_col(period_cols, tp)
        chosen.append((tp, col, used_p))

    def _find_val(df, candidates):
        for c in candidates:
            if c in df.columns:
                return pd.to_numeric(df[c], errors='coerce')
        return pd.Series(np.nan, index=df.index)

    out = pd.DataFrame({
        'Magnitude': _find_val(df_clean, ['mag', 'Earthquake Magnitude', 'Magnitude', 'M']),
        'Joyner-Boore Dist. (km)': _find_val(df_clean, ['dist', 'Joyner-Boore Dist. (km)', 'Joyner_Boore_Rjb', 'RJB']),
        'PGA (g)': _find_val(df_clean, ['pga', 'PGA (g)', 'PGA']),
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
