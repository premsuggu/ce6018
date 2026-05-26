import os
import sys
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# Add parent directory to path for cross-module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import load_dataset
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
FINAL_TRANSFER_EPOCHS = 1 
TRANSFER_PATIENCE = 60

# --- Workflow Flags ---
FORCE_RETRAIN_TRANSFER = True
CONTINUE_TRAINING_TRANSFER = False

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    print("Loading datasets for transfer learning...")
    data_src = load_dataset('nga')
    data_him = load_dataset('india')
    
    # Calculate indices to keep from source model
    target_indices_to_keep = [data_src['output_cols'].index(col) for col in data_him['output_cols'] if col in data_src['output_cols']]

    # Setup Scaling (Source Stats)
    scaler_X = StandardScaler().fit(data_src['X_train'])
    scaler_y = StandardScaler().fit(data_src['y_train'][:, target_indices_to_keep])

    X_tr_s = scaler_X.transform(data_him['X_train'])
    X_val_s = scaler_X.transform(data_him['X_val'])
    X_te_s = scaler_X.transform(data_him['X_test'])
    y_tr_s = scaler_y.transform(data_him['y_train'])
    y_val_s = scaler_y.transform(data_him['y_val'])
    y_te_s = scaler_y.transform(data_him['y_test'])

    source_zip = os.path.join(MODEL_SAVE_DIR, 'source_model_tabnet.zip')
    transfer_model_path = os.path.join(MODEL_SAVE_DIR, 'final_transfer_model')
    transfer_zip = f'{transfer_model_path}.zip'

    model = build_tabnet_regressor(BEST_TRANSFER_CFG, data_him['input_dim'], data_him['output_dim'], verbose=0)

    should_train = True
    if os.path.exists(transfer_zip) and not FORCE_RETRAIN_TRANSFER:
        print(f"Loading existing transfer model: {transfer_zip}")
        model.load_model(transfer_zip)
        if not CONTINUE_TRAINING_TRANSFER:
            print("Evaluation only.")
            should_train = False
    else:
        if not os.path.exists(source_zip):
            print("Source model missing. Run tabnet_src.py first.")
            return
        
        print("Truncating source model for Himalayan targets...")
        truncate_model_for_transfer(model, source_zip, target_indices_to_keep, data_src['output_dim'])

    if should_train:
        print(f"Fine-tuning model on Himalayan data ({data_him['output_dim']} targets)...")
        sa_start_idx = 0
        if 'log10_pga' in data_him['output_cols']: sa_start_idx += 1
        if 'log10_pgv' in data_him['output_cols']: sa_start_idx += 1
        
        train_transfer_model(
            model, X_tr_s, y_tr_s, X_val_s, y_val_s,
            BEST_TRANSFER_CFG, FINAL_TRANSFER_EPOCHS, scaler_y,
            sa_start_idx=sa_start_idx
        )
        model.save_model(transfer_model_path)

    pred_test_scaled = predict_scaled_network(model, X_te_s)
    evaluate_predictions(y_te_s, pred_test_scaled, scaler_y, "TabNet Himalayan Transfer Evaluation")

if __name__ == '__main__':
    main()
