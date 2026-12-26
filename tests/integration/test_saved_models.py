"""
Physics audit of the saved v2 checkpoints (skipped when a checkpoint is absent).

GNN checkpoints must pass every GMM rule on >= 98 % of the dense audit grid, the acceptance
threshold used for lambda selection in src/pipelines/nga.py.
TabNet does NOT reach 98 % (best: 96.2 % on P4 for NGA, 95.1 % on P5 for the Himalaya model, worst
violations ~0.1 ln; see docs/comparison/README.md). Its floor of 95 % is a regression guard that
records the achieved level, not an acceptance criterion.
"""

import json
import os

import numpy as np
import pytest

from src.common import PSA_COLS, period_seconds
from src.evaluation import physics_compliance

THRESHOLD = {'gnn': 0.98, 'tabnet': 0.95}
T_S = period_seconds(PSA_COLS)


def _tabnet(path):
    from src.pipelines.artifacts import load_tabnet_predictor
    return load_tabnet_predictor(path, device='cpu')


def _gnn(path):
    from src.pipelines.artifacts import load_gnn_predictor
    return load_gnn_predictor(path, device='cpu')[0]


@pytest.mark.parametrize('path, loader', [
    ('results/models/v2/tabnet_nga.zip', _tabnet),
    ('results/models/v2/gnn_nga.pt', _gnn),
    ('results/models/v2/tabnet_him.zip', _tabnet),
    ('results/models/v2/gnn_him.pt', _gnn),
])
def test_saved_model_obeys_gmm_physics(path, loader):
    if not os.path.exists(path):
        pytest.skip(f'{path} not present')
    audit = physics_compliance(loader(path).scenario, T_S)
    thr = THRESHOLD['tabnet' if 'tabnet' in path else 'gnn']
    failing = audit[audit['pass_rate'] < thr]
    assert failing.empty, f"{path} fails physics rules:\n{failing.to_string()}"
