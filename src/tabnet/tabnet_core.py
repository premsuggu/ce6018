import os
import json
import zipfile
import shutil
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pytorch_tabnet.tab_model import TabNetRegressor

# Add parent directory to path for cross-module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader import RANDOM_SEED
from utils import (
    DEVICE, log_domain_mse_loss, spectral_smoothness_penalty_from_scaled,
    evaluate_predictions
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/tabnet'
TABNET_DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# -----------------------------
# Model Building & Truncation
# -----------------------------

def build_tabnet_regressor(cfg, input_dim, output_dim, verbose=5):
    """Initializes a TabNetRegressor with the given configuration."""
    model = TabNetRegressor(
        n_d=cfg.get('n_d', 32),
        n_a=cfg.get('n_d', 32),
        n_steps=cfg.get('n_steps', 3),
        momentum=cfg.get('momentum', 0.01),
        lambda_sparse=cfg.get('lambda_sparse', 0.001),
        optimizer_params={'lr': cfg.get('lr', 0.003)},
        seed=RANDOM_SEED,
        device_name=TABNET_DEVICE_NAME,
        verbose=verbose,
        input_dim=input_dim,
        output_dim=output_dim,
    )
    model._set_network() 
    model.preds_mapper = {} # Required for save_model
    model.updated_params = model.get_params() # Required for save_model
    return model

    model._set_network() # Ensure self.network is created
    return model

def _find_output_layer_keys(state_dict, full_output_dim):
    """Detects the final linear projection layer keys in the TabNet state_dict."""
    weight_candidates = [
        k for k, v in state_dict.items()
        if torch.is_tensor(v) and v.ndim == 2 and v.shape[0] == full_output_dim
    ]
    if not weight_candidates:
        raise KeyError('Could not locate output layer weight key in state_dict.')

    preferred_w = [k for k in weight_candidates if 'final_mapping' in k]
    w_key = preferred_w[-1] if preferred_w else weight_candidates[-1]

    bias_key = None
    possible_bias = w_key.rsplit('.', 1)[0] + '.bias'
    if possible_bias in state_dict and torch.is_tensor(state_dict[possible_bias]):
        bias_key = possible_bias
    else:
        bias_candidates = [
            k for k, v in state_dict.items()
            if torch.is_tensor(v) and v.ndim == 1 and v.shape[0] == full_output_dim
        ]
        if bias_candidates:
            bias_key = bias_candidates[-1]

    return w_key, bias_key

def truncate_model_for_transfer(model, source_zip_path, keeper_indices, full_output_dim_fallback):
    """Loads a source model from zip and truncates its final layer in-memory."""
    extract_dir = 'temp_trunc_dir'
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)

    with zipfile.ZipFile(source_zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

    with open(os.path.join(extract_dir, 'model_params.json'), 'r') as f:
        params = json.load(f)

    full_output_dim = int(params.get('init_params', {}).get('output_dim', full_output_dim_fallback))
    pt_path = os.path.join(extract_dir, 'network.pt')
    state_dict = torch.load(pt_path, map_location='cpu', weights_only=False)

    w_key, b_key = _find_output_layer_keys(state_dict, full_output_dim)
    
    truncated_state_dict = state_dict.copy()
    truncated_state_dict[w_key] = state_dict[w_key][keeper_indices, :]
    if b_key is not None:
        truncated_state_dict[b_key] = state_dict[b_key][keeper_indices]

    model.network.load_state_dict(truncated_state_dict, strict=False)
    shutil.rmtree(extract_dir)
    print(f"Model truncated in-memory: {full_output_dim} -> {len(keeper_indices)} targets.")

# -----------------------------
# Training & Prediction Helpers
# -----------------------------

def set_trainable_tensors(model, unfreeze_tensors):
    """Freezes or unfreezes layers in the TabNet network for transfer learning."""
    params = list(model.network.parameters())
    for p in params:
        p.requires_grad = False

    if unfreeze_tensors == 'all' or (isinstance(unfreeze_tensors, str) and unfreeze_tensors.lower() == 'all'):
        for p in params: p.requires_grad = True
    else:
        k = int(unfreeze_tensors)
        for p in params[-min(k, len(params)):]:
            p.requires_grad = True

def train_transfer_model(model, Xtr, ytr, Xval, yval, cfg, epochs, scaler_y, sa_start_idx=1, patience=60, min_delta=1e-4):
    """Custom training loop for transfer learning."""
    model.network.to(DEVICE)
    set_trainable_tensors(model, cfg['unfreeze_tensors'])
    trainable = [p for p in model.network.parameters() if p.requires_grad]
    
    optimizer = optim.AdamW(trainable, lr=float(cfg['lr']), weight_decay=float(cfg.get('weight_decay', 0.0)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.6, patience=10) if cfg.get('use_scheduler', True) else None

    ds = TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=int(cfg['batch_size']), shuffle=True)

    Xval_t = torch.tensor(Xval, dtype=torch.float32, device=DEVICE)
    yval_t = torch.tensor(yval, dtype=torch.float32, device=DEVICE)

    best_val, wait, best_state = float('inf'), 0, None

    for epoch in range(int(epochs)):
        model.network.train()
        for xb, yb in dl:
            if xb.size(0) < 2: continue
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            yp = model.network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp
            
            loss = log_domain_mse_loss(yp, yb, scaler_y) + float(cfg.get('smoothness_lambda', 0.0)) * spectral_smoothness_penalty_from_scaled(yp, scaler_y, sa_start_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=2.0)
            optimizer.step()

        model.network.eval()
        with torch.no_grad():
            vyp = model.network(Xval_t)
            vyp = vyp[0] if isinstance(vyp, tuple) else vyp
            val_loss = log_domain_mse_loss(vyp, yval_t, scaler_y) + float(cfg.get('smoothness_lambda', 0.0)) * spectral_smoothness_penalty_from_scaled(vyp, scaler_y, sa_start_idx)
            val_loss = float(val_loss.item())

        if scheduler: scheduler.step(val_loss)

        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val - min_delta:
            best_val, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.network.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state: model.network.load_state_dict(best_state)

def predict_scaled_network(model, X_scaled, batch_size=2048):
    """Performs batched inference on scaled inputs using the raw network."""
    model.network.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            xb = torch.tensor(X_scaled[i:i+batch_size], dtype=torch.float32, device=DEVICE)
            yp = model.network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp
            outs.append(yp.cpu().numpy())
    return np.vstack(outs)
