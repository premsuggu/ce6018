"""Tests for model-agnostic metrics, mixed-effects sigma and the physics audit."""

import numpy as np
import pytest

from src.common import PSA_COLS, period_seconds
from src.evaluation import mixed_effects_sigma, physics_compliance, score_predictions
from tests.common.test_physics import reference_gmm


def test_mixed_effects_recovers_known_components():
    rng = np.random.default_rng(0)
    n_ev = 400
    ev = np.repeat(np.arange(n_ev), rng.integers(1, 30, n_ev))
    r = 0.2 + rng.normal(0, 0.4, n_ev)[ev] + rng.normal(0, 0.6, len(ev))
    s = mixed_effects_sigma(r, ev)
    assert s['c'] == pytest.approx(0.2, abs=0.06)
    assert s['tau'] == pytest.approx(0.4, abs=0.05)
    assert s['phi'] == pytest.approx(0.6, abs=0.03)
    assert s['sigma'] == pytest.approx(np.hypot(s['tau'], s['phi']))


def test_mixed_effects_vectorised_matches_columnwise():
    rng = np.random.default_rng(1)
    ev = np.repeat(np.arange(50), 5)
    r = rng.normal(0, 0.5, size=(50, 3))[ev] + rng.normal(size=(250, 3))
    full = mixed_effects_sigma(r, ev)
    for j in range(3):
        col = mixed_effects_sigma(r[:, j], ev)
        assert full['tau'][j] == pytest.approx(col['tau'], rel=1e-3)
        assert full['phi'][j] == pytest.approx(col['phi'], rel=1e-3)


def test_score_predictions_conventions():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(200, 4))
    p = y - 0.1                                             # model under-predicts by 0.1 ln
    s = score_predictions(y, p, np.repeat(np.arange(20), 10), PSA_COLS[:3])
    assert s['psa_bias_ln'] == pytest.approx(0.1)           # bias = observed - predicted
    assert s['psa_rmse_log10'] == pytest.approx(0.1 / np.log(10))
    assert list(s['per_output']['output']) == ['PGA'] + PSA_COLS[:3]


def test_physics_compliance_of_reference_gmm_is_perfect():
    df = physics_compliance(reference_gmm, period_seconds(PSA_COLS))
    assert (df['pass_rate'] == 1.0).all()
    assert len(df) == 7


def test_paired_bootstrap_detects_better_model():
    from src.evaluation import paired_bootstrap
    rng = np.random.default_rng(3)
    ev = np.repeat(np.arange(60), 8)
    y = rng.normal(size=(480, 4))
    good = y + rng.normal(0, 0.3, size=y.shape)
    bad = y + rng.normal(0, 0.6, size=y.shape)
    res = paired_bootstrap(y, good, bad, ev)
    assert res['rmse_diff'] < 0 and res['ci_high'] < 0 and res['p_a_better'] > 0.99
