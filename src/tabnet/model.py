"""
PyTorch TabNet model initialization, network extraction, inference, and serialization utilities.
"""

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor

DEFAULT_TABNET_CFG = {
    'n_d': 32,
    'n_a': 32,
    'n_steps': 3,
    'gamma': 1.3,
    'lambda_sparse': 1e-3,
    'momentum': 0.02,
    'lr': 3e-3,
    'seed': 42,
}


def build_tabnet_regressor(
    cfg: Optional[Dict[str, Any]] = None,
    input_dim: int = 8,
    output_dim: int = 91,
    device: Optional[str] = None,
    verbose: int = 0,
) -> TabNetRegressor:
    """
    Initializes a TabNetRegressor with specified architectural hyperparameters.
    Configures internal PyTorch network so model.network is immediately usable.
    """
    if cfg is None:
        cfg = DEFAULT_TABNET_CFG

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = TabNetRegressor(
        n_d=cfg.get('n_d', 32),
        n_a=cfg.get('n_a', 32),
        n_steps=cfg.get('n_steps', 3),
        gamma=cfg.get('gamma', 1.3),
        lambda_sparse=cfg.get('lambda_sparse', 1e-3),
        momentum=cfg.get('momentum', 0.02),
        n_independent=cfg.get('n_independent', 2),
        n_shared=cfg.get('n_shared', 2),
        optimizer_fn=torch.optim.Adam,
        optimizer_params={'lr': cfg.get('lr', 3e-3)},
        seed=cfg.get('seed', 42),
        device_name=device,
        verbose=verbose,
        input_dim=input_dim,
        output_dim=output_dim,
    )

    # Ghost-BatchNorm chunk size is a fit() argument in pytorch-tabnet, not an init
    # argument, so it is set on the instance before the network is built.
    model.virtual_batch_size = int(cfg.get('virtual_batch_size', 128))

    # Initialize PyTorch network internally
    model._set_network()
    model.preds_mapper = {}
    model.updated_params = model.get_params()

    return model


def save_tabnet_bundle(
    model: TabNetRegressor,
    norm_stats: Dict[str, Any],
    save_dir: Union[str, Path],
    model_name: str = "seismic_tabnet_nga",
) -> str:
    """
    Saves TabNet model (.zip) and its associated scaler statistics and metadata JSON.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    zip_path = save_dir / f"{model_name}.zip"
    meta_path = save_dir / f"{model_name}_metadata.json"

    # Save tabnet model
    model.save_model(str(zip_path).replace(".zip", ""))

    # Prepare serializable metadata
    meta = {
        'model_name': model_name,
        'input_dim': int(model.input_dim),
        'output_dim': int(model.output_dim),
        'virtual_batch_size': int(getattr(model, 'virtual_batch_size', 128)),
    }
    for k, v in norm_stats.items():
        if isinstance(v, np.ndarray):
            meta[k] = v.tolist()
        elif isinstance(v, list):
            meta[k] = v
        else:
            meta[k] = v

    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print(f"TabNet model bundle saved to {zip_path} and {meta_path}")
    return str(zip_path)


def load_tabnet_bundle(
    zip_path: Union[str, Path],
    device: Optional[str] = None,
) -> Tuple[TabNetRegressor, Dict[str, Any]]:
    """
    Loads a TabNet model (.zip) along with its metadata and scaler parameters.
    """
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Model zip not found at {zip_path}")

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Read model_params from zip to get input_dim and output_dim
    with zipfile.ZipFile(zip_path, 'r') as z:
        params_json = json.loads(z.read('model_params.json').decode('utf-8'))

    init_params = params_json.get('init_params', {})
    input_dim = init_params.get('input_dim', 8)
    output_dim = init_params.get('output_dim', 91)

    cfg = {
        'n_d': init_params.get('n_d', 32),
        'n_a': init_params.get('n_a', 32),
        'n_steps': init_params.get('n_steps', 3),
        'gamma': init_params.get('gamma', 1.3),
        'lambda_sparse': init_params.get('lambda_sparse', 1e-3),
        'momentum': init_params.get('momentum', 0.02),
        'n_independent': init_params.get('n_independent', 2),
        'n_shared': init_params.get('n_shared', 2),
    }
    meta_file = zip_path.parent / f"{zip_path.stem}_metadata.json"
    if meta_file.exists():
        with open(meta_file, 'r', encoding='utf-8') as f:
            cfg['virtual_batch_size'] = json.load(f).get('virtual_batch_size', 128)

    model = build_tabnet_regressor(cfg, input_dim=input_dim, output_dim=output_dim, device=device)
    model.load_model(str(zip_path))

    # Load metadata if present
    base_name = zip_path.stem
    meta_path = zip_path.parent / f"{base_name}_metadata.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path, 'r', encoding='utf-8') as f:
            raw_meta = json.load(f)
        for k, v in raw_meta.items():
            if isinstance(v, list) and k in ['x_mean', 'x_std', 'y_mean', 'y_std']:
                meta[k] = np.array(v, dtype=np.float32)
            else:
                meta[k] = v

    return model, meta


def predict_tabnet(
    model: TabNetRegressor,
    X_raw: np.ndarray,
    scaler_X: Any,
    scaler_y: Any,
    batch_size: int = 2048,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Performs inference given raw input features.
    Returns:
    - y_log10: Predicted values in log10 space.
    - y_linear: Predicted values in linear space (10^y_log10, units in g).
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.network.eval()
    model.network.to(device)

    X_scaled = scaler_X.transform(X_raw).astype(np.float32)
    outs = []

    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            xb = torch.tensor(X_scaled[i:i + batch_size], dtype=torch.float32, device=device)
            yp = model.network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp
            outs.append(yp.cpu().numpy())

    y_pred_scaled = np.vstack(outs)
    y_log10 = scaler_y.inverse_transform(y_pred_scaled)
    y_linear = 10.0 ** y_log10

    return y_log10, y_linear
