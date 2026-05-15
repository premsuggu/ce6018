import os
import sys
import numpy as np
import torch
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

# Add parent directory to path for cross-module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import load_dataset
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
SOURCE_MAX_EPOCHS = 1
SOURCE_PATIENCE = 40

# --- Workflow Flags ---
FORCE_RETRAIN_SOURCE = True    # Set to True to align with new data loader schema
CONTINUE_TRAINING_SOURCE = False 

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Load standardized data bundle
    data = load_dataset('nga')
    
    X_tr, X_val, X_te = data['X_train'], data['X_val'], data['X_test']
    y_tr, y_val, y_te = data['y_train'], data['y_val'], data['y_test']

    # Fit scalers
    scaler_X, scaler_y = StandardScaler(), StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr)
    y_tr_s = scaler_y.fit_transform(y_tr)
    
    X_val_s = scaler_X.transform(X_val)
    X_te_s = scaler_X.transform(X_te)
    y_val_s = scaler_y.transform(y_val)
    y_te_s = scaler_y.transform(y_te)

    source_model_path = os.path.join(MODEL_SAVE_DIR, 'source_model_tabnet')
    source_model_zip = f'{source_model_path}.zip'

    model = build_tabnet_regressor(SOURCE_CONFIG, data['input_dim'], data['output_dim'])

    def source_custom_loss(y_pred, y_true):
        mse_log = log_domain_mse_loss(y_pred, y_true, scaler_y)
        sa_start_idx = 0
        if 'log10_pga' in data['output_cols']: sa_start_idx += 1
        if 'log10_pgv' in data['output_cols']: sa_start_idx += 1
        smooth_loss = spectral_smoothness_penalty_from_scaled(y_pred, scaler_y, sa_start_idx=sa_start_idx)
        return mse_log + SOURCE_CONFIG['smoothness_lambda'] * smooth_loss

    should_train = True
    if os.path.exists(source_model_zip) and not FORCE_RETRAIN_SOURCE:
        print(f"Loading existing source model: {source_model_zip}")
        model.load_model(source_model_zip)
        if not CONTINUE_TRAINING_SOURCE:
            print("Evaluation only.")
            should_train = False

    if should_train:
        print(f"Training TabNet source model for nga with {data['output_dim']} targets...")
        batch_size = int(min(SOURCE_CONFIG['batch_size'], max(2, len(X_tr_s))))
        
        model.optimizer_fn = optim.AdamW
        model.optimizer_params = {'lr': SOURCE_CONFIG['lr'], 'weight_decay': SOURCE_CONFIG.get('weight_decay', 0.0)}
        model.scheduler_fn = optim.lr_scheduler.StepLR
        model.scheduler_params = {'step_size': SOURCE_CONFIG['scheduler_step_size'], 'gamma': SOURCE_CONFIG['scheduler_gamma']}

        model.fit(
            X_tr_s, y_tr_s,
            eval_set=[(X_val_s, y_val_s)],
            eval_metric=['mse'],
            max_epochs=SOURCE_MAX_EPOCHS,
            patience=SOURCE_PATIENCE,
            batch_size=batch_size,
            virtual_batch_size=max(8, batch_size // 4),
            drop_last=True,
            loss_fn=source_custom_loss,
        )
        model.save_model(source_model_path)

    pred_test_scaled = model.predict(X_te_s)
    evaluate_predictions(y_te_s, pred_test_scaled, scaler_y, "TabNet Source Model NGA Test Evaluation")

if __name__ == '__main__':
    main()
