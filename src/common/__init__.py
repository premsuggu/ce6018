"""
Shared building blocks used by both model families (TabNet and GNN):
features & targets, data cleaning, event splits and GMM physics constraints.
"""

from .features import (
    CLASS_MEAN_VS30,
    FAULT_COLS,
    NUM_PERIODS,
    PSA_COLS,
    build_feature_matrix,
    encode_india_mechanism,
    encode_nga_mechanism,
    period_seconds,
    vs30_from_class,
)
from .data import INDIA_PATH, NGA_PATH, clean_india, clean_nga, load_india, load_nga, target_matrix_ln
from .splits import fold_partition, load_split, make_event_folds, make_event_split, save_split
from .physics import RULES, GMMPhysicsLoss, build_probe_grids, rule_violations
