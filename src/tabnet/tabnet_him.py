import os
import sys
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# Add parent directory to path for cross-module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import load_nga_data, load_him_data, get_train_val_test_split
from utils import evaluate_predictions
from tabnet_core import (
    MODEL_SAVE_DIR, build_tabnet_regressor, truncate_model_for_transfer,
    train_transfer_model, predict_scaled_network
)

# -----------------------------
# Configuration
# -----------------------------
BEST_TRANSFER_CFG = {
    'lr': 0.003,
    'batch_size': 64,
    'lambda_sparse': 0.0003,
    'unfreeze_tensors': 70,
    'smoothness_lambda': 0.05,
    'weight_decay': 1e-6,
    'use_scheduler': True,
}
FINAL_TRANSFER_EPOCHS = 300
TRANSFER_PATIENCE = 60

# --- Workflow Flags ---
FORCE_RETRAIN_TRANSFER = False    # If True, starts from truncated source even if transfer model exists
CONTINUE_TRAINING_TRANSFER = False # If True and transfer model exists, loads and continues training

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    # Need NGA data for matching statistics
    print("Loading NGA data for transfer scaling alignment...")
    nga_clean, nga_period_cols = load_nga_data()
    source_output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]
    
    input_cols = [
        'Earthquake Magnitude', 'Joyner-Boore Dist. (km)',
        'Mechanism Based on Rake Angle', 'NEHRP_Class_Encoded',
        'log10_Vs30_proxy', 'log10_Rjb',
    ]
    X_src = nga_clean[input_cols].values
    y_src = nga_clean[source_output_cols].values
    X_src_tr, _, _, y_src_tr, _, _, _, _, _ = get_train_val_test_split(X_src, y_src)

    scaler_X = StandardScaler().fit(X_src_tr)

    # Load Himalayan data
    him_clean, common_periods, target_indices_to_keep, full_source_dim = load_him_data()
    transfer_output_cols = ['log10_PGA'] + [f'log10_{p}' for p in common_periods]

    X_him = him_clean[input_cols].values
    y_him = him_clean[transfer_output_cols].values
    X_him_tr, X_him_val, X_him_te, y_him_tr, y_him_val, y_him_te, _, _, _ = get_train_val_test_split(X_him, y_him)

    X_tr_scaled = scaler_X.transform(X_him_tr)
    X_val_scaled = scaler_X.transform(X_him_val)
    X_te_scaled = scaler_X.transform(X_him_te)

    scaler_y = StandardScaler()
    scaler_y.fit(y_src_tr[:, target_indices_to_keep])
    
    y_tr_scaled = scaler_y.transform(y_him_tr)
    y_val_scaled = scaler_y.transform(y_him_val)
    y_te_scaled = scaler_y.transform(y_him_te)

    source_zip = os.path.join(MODEL_SAVE_DIR, 'source_model_tabnet.zip')
    transfer_model_path = os.path.join(MODEL_SAVE_DIR, 'final_transfer_model')
    transfer_zip = f'{transfer_model_path}.zip'

    model = build_tabnet_regressor(BEST_TRANSFER_CFG, len(input_cols), len(transfer_output_cols), verbose=0)

    should_train = True
    # If transfer model exists and we aren't forcing a restart from source
    if os.path.exists(transfer_zip) and not FORCE_RETRAIN_TRANSFER:
        print(f"Loading existing transfer model: {transfer_zip}")
        model.load_model(transfer_zip)
        if not CONTINUE_TRAINING_TRANSFER:
            print("Evaluation only (set CONTINUE_TRAINING_TRANSFER=True to train further).")
            should_train = False
        else:
            print(f"Continuing transfer training for {FINAL_TRANSFER_EPOCHS} more epochs...")
    else:
        # Either no transfer model, or we want to start fresh from source
        if not os.path.exists(source_zip):
            raise FileNotFoundError(f"Source model not found at {source_zip}. Run tabnet_src.py first.")
        
        print("Initializing transfer model from truncated source...")
        # Truncate source in-memory into our model
        truncate_model_for_transfer(model, source_zip, target_indices_to_keep, full_source_dim)
        print("Starting transfer training from scratch...")

    if should_train:
        train_transfer_model(
            model, X_tr_scaled, y_tr_scaled, X_val_scaled, y_val_scaled,
            BEST_TRANSFER_CFG, FINAL_TRANSFER_EPOCHS, scaler_y,
            patience=TRANSFER_PATIENCE
        )
        model.save_model(transfer_model_path)
        print(f"Transfer model saved to {transfer_zip}")

    pred_test_scaled = predict_scaled_network(model, X_te_scaled)
    evaluate_predictions(y_te_scaled, pred_test_scaled, scaler_y, "Himalayan Transfer Model Test Evaluation")

if __name__ == '__main__':
    main()
