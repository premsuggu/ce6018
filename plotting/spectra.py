import numpy as np
from config import load_evaluation_data, DATASET_TYPE, MODEL_TYPE, PLOTS_DIR, CLASS_MEAN_VS30, _mechanism_label, build_input_vector
import kit
import pandas as pd

def main():
    data = load_evaluation_data()
    ev = data['ev']
    periods = data['periods']
    offset = data['offset']
    has_pgv = data['has_pgv']
    predict_fn = data['predict_fn']
    scaler_X = data['scaler_X']
    scaler_y = data['scaler_y']
    df_clean = data['df_clean']
    poly = data['poly']
    
    # 2. Evaluation
    kit.r2_bars(ev["r2_per_output"], f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} R2 Scores", PLOTS_DIR / "r2_scores.png")
    kit.selected_scatter(ev, periods, f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} Predictions", has_pgv, PLOTS_DIR / "pred_scatter.png")
    kit.spectral(ev, periods, f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()} Spectral Performance", offset, PLOTS_DIR / "spectral_band.png")
    
    # 4. Parametric Spectra
    def generate_synthetic_predictions(mw, rjb, mech, cls):
        x = build_input_vector(data['input_cols'], mag=mw, dist=rjb, mech=mech, cls=cls)
        x_scaled = scaler_X.transform(x)
        # Apply polynomial features if needed
        if poly is not None:
            x_scaled = poly.transform(x_scaled)
        y_s = predict_fn(x_scaled)
        y_log = scaler_y.inverse_transform(y_s)[0]
        sa_vals = 10 ** y_log[offset:offset + len(periods)]
        return periods, np.nan_to_num(sa_vals, nan=1e-12)

    mw_default = 6.5
    rjb_default = 20.0
    mech_default = 0.0
    cls_default = "B"
    
    # Representative mechanisms to avoid "Mechanism Explosion"
    # 0=SS, 90=Thrust, -90=Normal
    rep_mechs = [0.0, 90.0, -90.0]

    sets = [
        ([(f"R_jb={r:g} km", *generate_synthetic_predictions(mw_default, r, mech_default, cls_default)) for r in [5, 25, 50, 75]], 
         f"M_w={mw_default:.1f}, V_s30={CLASS_MEAN_VS30[cls_default]:.0f} m/s, {_mechanism_label(mech_default)}"),
        
        ([(f"M_w={mm:g}", *generate_synthetic_predictions(mm, rjb_default, mech_default, cls_default)) for mm in [4.5, 5.5, 6.5, 7.5]], 
         f"R_jb={rjb_default:.0f} km, V_s30={CLASS_MEAN_VS30[cls_default]:.0f} m/s, {_mechanism_label(mech_default)}"),
        
        ([(f"Site {c}", *generate_synthetic_predictions(mw_default, rjb_default, mech_default, c)) for c in ["B", "C", "D", "E"]], 
         f"M_w={mw_default:.1f}, R_jb={rjb_default:.0f} km, {_mechanism_label(mech_default)}"),
        
        ([(f"{_mechanism_label(mv)} ({mv:g})", *generate_synthetic_predictions(mw_default, rjb_default, mv, cls_default)) for mv in rep_mechs], 
         f"M_w={mw_default:.1f}, R_jb={rjb_default:.0f} km, V_s30={CLASS_MEAN_VS30[cls_default]:.0f} m/s"),
    ]

    kit.param_panel(sets, periods, f"{MODEL_TYPE.upper()} {DATASET_TYPE.upper()}", PLOTS_DIR / "param_spectra.png")
    
    print("Spectra and evaluation plots saved successfully.")

if __name__ == "__main__":
    main()
