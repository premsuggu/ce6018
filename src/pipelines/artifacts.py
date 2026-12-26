"""
Loading saved v2 checkpoints as predictors (used by notebooks, tests and pipelines).
"""

import json
from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from .predictors import GNNPredictor, TabNetPredictor

MODELS_DIR = Path('results') / 'models' / 'v2'


def _scaler(mean, std) -> StandardScaler:
    s = StandardScaler()
    s.mean_, s.scale_, s.var_ = np.asarray(mean, float), np.asarray(std, float), np.asarray(std, float) ** 2
    s.n_features_in_ = len(s.mean_)
    s.n_samples_seen_ = 1
    return s


def load_tabnet_predictor(path=MODELS_DIR / 'tabnet_nga.zip', device=None) -> TabNetPredictor:
    from ..tabnet.model import load_tabnet_bundle
    model, meta = load_tabnet_bundle(path, device=device)
    return TabNetPredictor(model, _scaler(meta['x_mean'], meta['x_std']), _scaler(meta['y_mean'], meta['y_std']),
                           device=device)


def load_gnn_predictor(path=MODELS_DIR / 'gnn_nga.pt', device=None) -> Tuple[GNNPredictor, dict]:
    """Returns (predictor, checkpoint dict); the checkpoint holds cfg, lambda and history."""
    from ..gnn.model import load_seismic_gnn
    model, ns, ckpt = load_seismic_gnn(str(path), device=device)
    return GNNPredictor(model, ns, k_neighbors=ckpt.get('cfg', {}).get('k', 4), device=device), ckpt


def read_summary(path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
