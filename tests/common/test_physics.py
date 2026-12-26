"""
Tests for the shared GMM physics rules (src/common/physics.py).

A hand-built GMM with BSSA14-style functional form obeys every rule, so it must get zero
penalty; deliberately broken variants must be penalised by the matching rule only.
"""

import numpy as np
import pytest
import torch

from src.common import PSA_COLS, period_seconds
from src.common.physics import RULES, GMMPhysicsLoss

T = period_seconds(PSA_COLS)


def reference_gmm(rjb, vs30, mw, fault, c3=-0.004, c2=0.15, e6=0.3, clin=-0.6, spread=-1.2):
    """ln Y = F_E(M) + (c1 + c2 (M - 4.5)) ln sqrt(R^2 + h^2) + c3 R + clin ln(Vs30/760) + shape(T)."""
    mh = 6.2
    fe = np.where(mw <= mh, 1.4 * (mw - mh) - 0.05 * (mw - mh) ** 2, e6 * (mw - mh))
    r = np.sqrt(rjb ** 2 + 25.0)
    base = fe + (spread + c2 * (mw - 4.5)) * np.log(r) + c3 * r + clin * np.log(np.minimum(vs30, 1500.0) / 760.0)
    shape = np.concatenate([[0.0], 0.8 * np.exp(-np.log(T / 0.2) ** 2) - 0.5 * np.log1p(T)])
    shape[1] = 0.0                       # PSA(0.01 s) == PGA
    return base[:, None] + shape[None, :] + 0.3 * fault[:, 1:2]


def torch_fn(gmm, **kw):
    return lambda r, v, m, f: torch.tensor(gmm(r.numpy().astype(float), v.numpy().astype(float),
                                               m.numpy().astype(float), f.numpy().astype(float), **kw),
                                           dtype=torch.float32)


@pytest.fixture(scope='module')
def loss():
    return GMMPhysicsLoss(T)


def test_physical_gmm_has_zero_penalty(loss):
    total, logs = loss(torch_fn(reference_gmm))
    assert total.item() == pytest.approx(0.0, abs=1e-6)
    for rule in RULES:
        assert logs[rule] == pytest.approx(0.0, abs=1e-6)


def test_pure_power_law_decay_is_not_penalised_by_curvature(loss):
    """The old GNN curvature term penalised straight log-log decay; the new one must not."""
    _, logs = loss(torch_fn(reference_gmm, c3=0.0))
    assert logs['P2_distance_curvature'] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('kwargs, rule', [
    ({'spread': 0.5, 'c2': 0.0, 'c3': 0.0}, 'P1_distance_decay'),       # motion grows with distance
    ({'c3': +0.01}, 'P2_distance_curvature'),                          # upward far-field hook
    ({'e6': -0.5}, 'P3_magnitude_scaling'),                            # bigger events weaker
    ({'e6': 3.0}, 'P4_magnitude_saturation'),                          # super-linear above hinge
    ({'c2': -0.2}, 'P5_magnitude_distance_scaling'),                   # gap shrinks with distance
    ({'clin': +0.6}, 'P6_site_amplification'),                         # rock amplifies more than soil
])
def test_each_rule_detects_its_violation(loss, kwargs, rule):
    _, logs = loss(torch_fn(reference_gmm, **kwargs))
    assert logs[rule] > 1e-4


def test_short_period_limit():
    loss = GMMPhysicsLoss(T)

    def shifted(r, v, m, f):
        y = reference_gmm(r, v, m, f)
        y[:, 0] += 0.5                   # PGA far from PSA(0.01 s)
        return y
    _, logs = loss(torch_fn(shifted))
    assert logs['P7_short_period_limit'] > 0.1


def test_no_fault_ordering_rule():
    assert not any('fault' in r.lower() or 'mech' in r.lower() for r in RULES)


def test_penalty_is_differentiable():
    loss = GMMPhysicsLoss(T[:5])
    w = torch.zeros(1, requires_grad=True)

    def fn(r, v, m, f):                  # Y increases with distance -> P1 violated
        return (w + 0.1) * torch.log(r)[:, None].repeat(1, 6)
    total, _ = loss(fn)
    total.backward()
    assert w.grad is not None and w.grad.abs().item() > 0


def test_randomised_probes_change_in_train_mode_and_are_fixed_in_eval_mode():
    loss = GMMPhysicsLoss(T[:5], seed=1)
    seen = []

    def spy(r, v, m, f):
        seen.append(r.clone())
        return torch.zeros(len(r), 6)
    loss.train(); loss(spy); loss(spy)
    loss.eval(); loss(spy); loss(spy)
    assert not torch.equal(seen[0], seen[1])          # fresh collocation points each training call
    assert torch.equal(seen[2], seen[3])              # deterministic for validation / audit
    assert torch.equal(seen[2], loss.rjb)


def test_physical_gmm_has_zero_penalty_on_randomised_probes():
    loss = GMMPhysicsLoss(T, seed=3)
    loss.train()
    for _ in range(5):
        total, _ = loss(torch_fn(reference_gmm))
        assert total.item() == pytest.approx(0.0, abs=1e-6)
