"""
Model-agnostic evaluation: metrics with fixed conventions, mixed-effects sigma and a
physics-compliance audit. Used identically for TabNet and the GNN.
"""

from .metrics import paired_bootstrap, score_predictions, summary_row
from .physics_check import compliance_summary, physics_compliance
from .sigma import mixed_effects_sigma
