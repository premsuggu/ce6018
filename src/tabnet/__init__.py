"""
Seismic TabNet Modeling Package for Ground Motion Prediction.
"""

from .dataset import (
    CLASS_MEAN_VS30,
    FEATURE_COLS,
    NUM_PERIODS,
    PSA_COLS,
    TARGET_COLS,
    TabNetDataBundle,
    clean_nga_tabular,
    period_to_float,
    prepare_nga_tabnet_bundle,
    split_tabular_events,
)
from .loss import LogDomainMSELoss, SpectralSmoothnessLoss, TabNetPhysicsLoss
from .metrics import (
    compute_tabnet_residuals,
    evaluate_tabnet_predictions,
    per_period_tabnet_metrics,
)
from .model import (
    build_tabnet_regressor,
    load_tabnet_bundle,
    predict_tabnet,
    save_tabnet_bundle,
)
from .trainer import EarlyStopping, train_tabnet_staged, train_tabnet_with_physics

__all__ = [
    'PSA_COLS',
    'NUM_PERIODS',
    'FEATURE_COLS',
    'TARGET_COLS',
    'CLASS_MEAN_VS30',
    'period_to_float',
    'clean_nga_tabular',
    'split_tabular_events',
    'TabNetDataBundle',
    'prepare_nga_tabnet_bundle',
    'build_tabnet_regressor',
    'save_tabnet_bundle',
    'load_tabnet_bundle',
    'predict_tabnet',
    'LogDomainMSELoss',
    'SpectralSmoothnessLoss',
    'TabNetPhysicsLoss',
    'EarlyStopping',
    'train_tabnet_with_physics',
    'train_tabnet_staged',
    'evaluate_tabnet_predictions',
    'compute_tabnet_residuals',
    'per_period_tabnet_metrics',
]
