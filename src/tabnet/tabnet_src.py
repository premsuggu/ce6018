import os
import sys
import numpy as np
import torch
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

# Add parent directory to path for cross-module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import load_nga_data, get_train_val_test_split
from utils import evaluate_predictions, log_domain_mse_loss, spectral_smoothness_penalty_from_scaled
from tabnet_core import MODEL_SAVE_DIR, build_tabnet_regressor

# -----------------------------
# Configuration
# -----------------------------
SOURCE_CONFIG = {
    'n_d': 32,
    'n_steps': 3,
    'momentum': 0.01,
    'lambda_sparse': 0.001,
    'lr': 0.003,
    'batch_size': 256,
    'weight_decay': 1e-5,
    'scheduler_step_size': 25,
    'scheduler_gamma': 0.85,
    'smoothness_lambda': 0.02,
}
SOURCE_MAX_EPOCHS = 200
SOURCE_PATIENCE = 40

# --- Workflow Flags ---
FORCE_RETRAIN_SOURCE = False    # If True, starts from scratch even if model exists
CONTINUE_TRAINING_SOURCE = False # If True and model exists, loads and continues training

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    nga_clean, nga_period_cols = load_nga_data()

    input_cols = [
        'Earthquake Magnitude', 'Joyner-Boore Dist. (km)',
        'Mechanism Based on Rake Angle', 'NEHRP_Class_Encoded',
        'log10_Vs30_proxy', 'log10_Rjb',
    ]
    source_output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]

    X = nga_clean[input_cols].values
    y = nga_clean[source_output_cols].values
    
    X_tr, X_val, X_test, y_tr, y_val, y_test, _, _, _ = get_train_val_test_split(X, y)

    # Fit scalers on training data
    scaler_X, scaler_y = StandardScaler(), StandardScaler()
    X_tr_scaled = scaler_X.fit_transform(X_tr)
    y_tr_scaled = scaler_y.fit_transform(y_tr)

    # Transform validation and test sets
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)

    source_model_path = os.path.join(MODEL_SAVE_DIR, 'source_model_tabnet')
    source_model_zip = f'{source_model_path}.zip'

    model = build_tabnet_regressor(SOURCE_CONFIG, len(input_cols), len(source_output_cols))

    def source_custom_loss(y_pred, y_true):
        mse_log = log_domain_mse_loss(y_pred, y_true, scaler_y)
        smooth_loss = spectral_smoothness_penalty_from_scaled(y_pred, scaler_y, sa_start_idx=2)
        return mse_log + SOURCE_CONFIG['smoothness_lambda'] * smooth_loss

    should_train = True
    if os.path.exists(source_model_zip) and not FORCE_RETRAIN_SOURCE:
        print(f"Loading existing source model: {source_model_zip}")
        model.load_model(source_model_zip)
        if not CONTINUE_TRAINING_SOURCE:
            print("Evaluation only (set CONTINUE_TRAINING_SOURCE=True to train further).")
            should_train = False
        else:
            print(f"Continuing training for {SOURCE_MAX_EPOCHS} more epochs...")

    if should_train:
        print(f"Training source model with {len(source_output_cols)} targets...")
        batch_size = int(min(SOURCE_CONFIG['batch_size'], max(2, len(X_tr_scaled))))
        
        # Override optimizer and scheduler
        model.optimizer_fn = optim.AdamW
        model.optimizer_params = {'lr': SOURCE_CONFIG['lr'], 'weight_decay': SOURCE_CONFIG.get('weight_decay', 0.0)}
        model.scheduler_fn = optim.lr_scheduler.StepLR
        model.scheduler_params = {'step_size': SOURCE_CONFIG['scheduler_step_size'], 'gamma': SOURCE_CONFIG['scheduler_gamma']}

        model.fit(
            X_tr_scaled, y_tr_scaled,
            eval_set=[(X_val_scaled, y_val_scaled)],
            eval_metric=['mse'],
            max_epochs=SOURCE_MAX_EPOCHS,
            patience=SOURCE_PATIENCE,
            batch_size=batch_size,
            virtual_batch_size=max(8, batch_size // 4),
            drop_last=True,
            loss_fn=source_custom_loss,
        )
        model.save_model(source_model_path)
        print(f"Source model saved to {source_model_zip}")

    pred_test_scaled = model.predict(X_test_scaled)
    evaluate_predictions(y_test_scaled, pred_test_scaled, scaler_y, "Source Model Test Evaluation")

if __name__ == '__main__':
    main()
