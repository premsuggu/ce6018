"""
Physics constraints of ground motion models (GMMs), shared by TabNet and the GNN.

The *same* rule definitions are used (a) as a differentiable training penalty
(`GMMPhysicsLoss`) and (b) by the evaluation checker (src/evaluation/physics_check.py)
on a denser probe grid, so "what is trained" and "what is reported" agree.

All rules act on natural-log predictions ln(Y) with output order
[PGA, PSA(T1), ..., PSA(TP)]. Every rule is a zero-margin hinge: it only penalises
a model that violates the physics, it never forces artificial separation.

Rules (see docs/comparison/physics_constraints.md for the seismological basis):
  P1 distance decay        d lnY / d lnR      <= 0
  P2 distance curvature    d2 lnY / d(lnR)^2  <= 0   (near-source saturation + anelastic
                                                       attenuation => concave in log-log)
  P3 magnitude scaling     d lnY / dM         >= 0
  P4 magnitude saturation  d2 lnY / dM^2      <= 0   for M >= 6 (above the hinge)
  P5 magnitude-dependent   lnY(M2) - lnY(M1) non-decreasing with R (larger events
     distance scaling                                  attenuate more slowly)
  P6 linear site response  d lnY / d lnVs30   <= 0   only where site response is linear:
                                                       weak shaking (all periods) and
                                                       T >= 1 s (all scenarios)
  P7 short-period limit    |lnPSA(0.01 s) - lnPGA| <= tol (a rigid oscillator tracks PGA)
Fault-mechanism ordering is deliberately NOT constrained: it is an empirical, period-
dependent effect on which the NGA-West2 models disagree, so the data decide it.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MECHS = np.array([[1.0, 0.0, 0.0],   # strike-slip
                  [0.0, 1.0, 0.0],   # reverse
                  [0.0, 0.0, 1.0]])  # normal

RULES = ['P1_distance_decay', 'P2_distance_curvature', 'P3_magnitude_scaling',
         'P4_magnitude_saturation', 'P5_magnitude_distance_scaling', 'P6_site_amplification',
         'P7_short_period_limit']

# Scenario predictor signature: (rjb, vs30, mw, fault[K,3]) tensors -> ln(Y) [K, 1+P]
ScenarioFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _grid(axes: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Tuple[int, ...]]:
    """Cartesian product of named axes (indexing='ij'), flattened. 'mech' indexes MECHS."""
    names = list(axes)
    mesh = np.meshgrid(*[axes[n] for n in names], indexing='ij')
    shape = mesh[0].shape
    flat = {n: m.ravel() for n, m in zip(names, mesh)}
    fault = MECHS[flat['mech'].astype(int)]
    return {'rjb': flat['R'], 'vs30': flat['V'], 'mw': flat['M'], 'fault': fault}, shape


def build_probe_grids(
    r_min: float = 1.0,
    r_max: float = 300.0,
    dense: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, dict]:
    """
    Builds the synthetic scenario grids. `dense=True` gives the (finer) evaluation grid.
    Distances are evenly spaced in ln R so finite differences are true log-log derivatives.

    With `rng`, the grids are randomised (stochastic collocation, as in PINNs): the ln R and
    ln Vs30 ladders are shifted by a random fraction of their step (spacing stays even, so the
    second differences remain valid), magnitude levels and ladder positions are jittered. Drawn
    afresh at every training step, the probes then cover the whole domain, so a model cannot
    satisfy the rules only at fixed points (a piecewise model such as TabNet otherwise can).
    """
    u = (lambda lo, hi, size=None: rng.uniform(lo, hi, size)) if rng is not None else None
    n_r = 40 if dense else 20
    mags = np.arange(4.5, 7.51, 0.5) if dense else np.array([4.5, 5.5, 6.5, 7.5])
    vs_d = np.array([200., 300., 450., 600., 760., 1000.]) if dense else np.array([270., 480., 760., 1100.])
    m_sat = np.round(np.arange(6.0, 7.81, 0.15 if dense else 0.3), 3)
    sat_r = np.array([1., 5., 20., 60., 150.])
    n_v = 12 if dense else 8

    lnr = np.linspace(np.log(r_min), np.log(r_max), n_r)
    if u is not None:
        lnr = lnr + u(0.0, 1.0) * (lnr[1] - lnr[0])
        mags = np.sort(mags + u(-0.4, 0.4, len(mags)))          # levels stay 0.2+ apart and ordered
        vs_d = vs_d * np.exp(u(-0.25, 0.25, len(vs_d)))
        m_sat = 6.0 + u(0.0, 0.25) + 0.25 * np.arange(7)          # 6.0-7.75, even spacing
        sat_r = sat_r * np.exp(u(-0.3, 0.3, len(sat_r)))

    grids = {}
    # Grid A: distance ladders (axes: mech, V, M, R)
    pts, shape = _grid({'mech': np.arange(3), 'V': vs_d, 'M': mags, 'R': np.exp(lnr)})
    grids['distance'] = {**pts, 'shape': shape}

    # Grid B: magnitude saturation ladders, M >= 6 (axes: mech, V, R, M)
    pts, shape = _grid({'mech': np.arange(3), 'V': np.array([270., 760.]), 'R': sat_r, 'M': m_sat})
    grids['saturation'] = {**pts, 'shape': shape}

    # Grid C: site ladders (axes: mech, scenario, V). Scenario = (M, R).
    weak = [(4.5, 5.), (4.5, 20.), (4.5, 60.), (5.5, 20.), (5.5, 50.), (5.5, 100.),
            (6.5, 60.), (6.5, 150.), (7.5, 100.), (7.5, 200.)]
    strong = [(6.5, 1.), (6.5, 10.), (7.5, 1.), (7.5, 10.), (7.5, 30.)]
    scen = np.array(weak + strong)
    lnv = np.linspace(np.log(180.), np.log(1500.), n_v)
    if u is not None:
        scen[:, 1] = scen[:, 1] * np.exp(u(-0.2, 0.2, len(scen)))   # keeps the weak/strong split
        lnv = lnv + u(-0.5, 0.5) * (lnv[1] - lnv[0])
    vs = np.exp(lnv)
    mech_i, sc_i, v_i = np.meshgrid(np.arange(3), np.arange(len(scen)), np.arange(n_v), indexing='ij')
    grids['site'] = {
        'rjb': scen[sc_i.ravel(), 1], 'mw': scen[sc_i.ravel(), 0], 'vs30': vs[v_i.ravel()],
        'fault': MECHS[mech_i.ravel()], 'shape': mech_i.shape,
        'weak': np.array([True] * len(weak) + [False] * len(strong)),
    }
    return grids


def rule_violations(
    Y: Dict[str, torch.Tensor],
    grids: Dict[str, dict],
    periods_s: np.ndarray,
    pga_tol: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    Signed violation tensors per rule (> 0 means the physics is violated).
    Y[name] is ln(Y) reshaped to grids[name]['shape'] + (D,), D = 1 + P.
    The last axis before D is the axis the rule differentiates along.
    """
    D = Y['distance'].shape[-1]
    t = np.concatenate([[0.0], periods_s])[:D]          # PGA treated as T = 0
    out = {}

    Yd = Y['distance']                                   # [mech, V, M, R, D]
    slope_r = Yd[..., 1:, :] - Yd[..., :-1, :]
    out['P1_distance_decay'] = slope_r
    out['P2_distance_curvature'] = slope_r[..., 1:, :] - slope_r[..., :-1, :]
    dM = Yd[:, :, 1:] - Yd[:, :, :-1]                    # along M
    out['P3_magnitude_scaling'] = -dM
    out['P5_magnitude_distance_scaling'] = -(dM[..., 1:, :] - dM[..., :-1, :])

    Ys = Y['saturation']                                 # [mech, V, R, M, D]
    dMs = Ys[..., 1:, :] - Ys[..., :-1, :]
    out['P3_magnitude_scaling'] = torch.cat([out['P3_magnitude_scaling'].reshape(-1, D),
                                             (-dMs).reshape(-1, D)], dim=0)
    out['P4_magnitude_saturation'] = dMs[..., 1:, :] - dMs[..., :-1, :]

    Yv = Y['site']                                       # [mech, scen, V, D]
    dV = Yv[..., 1:, :] - Yv[..., :-1, :]
    weak = torch.as_tensor(grids['site']['weak'], device=Yv.device).view(1, -1, 1, 1)
    long_t = torch.as_tensor(t >= 1.0, device=Yv.device).view(1, 1, 1, -1)
    applies = weak | long_t                              # linear site-response regime only
    out['P6_site_amplification'] = torch.where(applies, dV, torch.full_like(dV, -1.0))

    if D > 1 and len(periods_s) and periods_s[0] <= 0.011:
        flat = Yd.reshape(-1, D)
        out['P7_short_period_limit'] = (flat[:, 0] - flat[:, 1]).abs() - pga_tol
    return out


class GMMPhysicsLoss(nn.Module):
    """
    Differentiable physics penalty. Call with a scenario predictor that maps raw
    physical scenarios to ln(Y); each model family supplies its own predictor
    (see src/tabnet/loss.py and src/gnn/loss.py).

        total = sum_k w_k * mean(relu(violation_k))     (+ optional spectral smoothness)

    In training mode (the default) with `randomize=True`, fresh randomised probe grids are
    drawn on every call (see `build_probe_grids`); in eval mode the fixed grid is used, so
    validation values are deterministic. Trainers switch the module with .train() / .eval().
    """

    def __init__(
        self,
        periods_s: Sequence[float],
        weights: Optional[Dict[str, float]] = None,
        w_smooth: float = 0.0,
        r_max: float = 300.0,
        pga_tol: float = 0.05,
        randomize: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.r_max = r_max
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.periods_s = np.asarray(periods_s, dtype=float)
        self.weights = {r: 1.0 for r in RULES}
        if weights:
            self.weights.update(weights)
        self.w_smooth = w_smooth
        self.pga_tol = pga_tol
        self.grids = build_probe_grids(r_max=r_max)
        self._names = list(self.grids)
        self._sizes = [len(self.grids[n]['rjb']) for n in self._names]
        cat = lambda k: np.concatenate([self.grids[n][k] for n in self._names])
        self.register_buffer('rjb', torch.tensor(cat('rjb'), dtype=torch.float32))
        self.register_buffer('vs30', torch.tensor(cat('vs30'), dtype=torch.float32))
        self.register_buffer('mw', torch.tensor(cat('mw'), dtype=torch.float32))
        self.register_buffer('fault', torch.tensor(np.concatenate([self.grids[n]['fault'] for n in self._names]),
                                                   dtype=torch.float32))
        lnT = np.log(self.periods_s)
        self.register_buffer('lnT', torch.tensor(lnT, dtype=torch.float32))

    def split(self, y_ln: torch.Tensor) -> Dict[str, torch.Tensor]:
        parts = torch.split(y_ln, self._sizes, dim=0)
        return {n: p.reshape(*self.grids[n]['shape'], y_ln.shape[-1]) for n, p in zip(self._names, parts)}

    def smoothness(self, psa_ln: torch.Tensor) -> torch.Tensor:
        """Mean squared second derivative of lnPSA w.r.t. lnT on the non-uniform period grid."""
        x = self.lnT
        if psa_ln.shape[-1] < 3:
            return psa_ln.new_zeros(())
        h1, h2 = x[1:-1] - x[:-2], x[2:] - x[1:-1]
        d2 = 2.0 * ((psa_ln[:, 2:] - psa_ln[:, 1:-1]) / h2 - (psa_ln[:, 1:-1] - psa_ln[:, :-2]) / h1) / (h1 + h2)
        return d2.pow(2).mean()

    def _probes(self):
        """Fixed probe tensors, or a freshly randomised set in training mode."""
        if not (self.training and self.randomize):
            return self.rjb, self.vs30, self.mw, self.fault
        g = build_probe_grids(r_max=self.r_max, rng=self.rng)
        dev = self.rjb.device
        cat = lambda k: torch.tensor(np.concatenate([g[n][k] for n in self._names]), dtype=torch.float32, device=dev)
        return cat('rjb'), cat('vs30'), cat('mw'), cat('fault')

    def forward(self, scenario_fn: ScenarioFn) -> Tuple[torch.Tensor, Dict[str, float]]:
        y_ln = scenario_fn(*self._probes())
        viol = rule_violations(self.split(y_ln), self.grids, self.periods_s, self.pga_tol)
        total = y_ln.new_zeros(())
        logs = {}
        for name, v in viol.items():
            term = F.relu(v).mean()
            total = total + self.weights.get(name, 1.0) * term
            logs[name] = float(term.detach())
        if self.w_smooth > 0:
            sm = self.smoothness(self.split(y_ln)['distance'].reshape(-1, y_ln.shape[-1])[:, 1:])
            total = total + self.w_smooth * sm
            logs['smoothness'] = float(sm.detach())
        logs['total_phys'] = float(total.detach())
        return total, logs
