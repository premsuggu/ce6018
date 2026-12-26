"""
Physics-compliance audit of a trained model over all 91 outputs and all mechanisms.

Uses the rule definitions of src/common/physics.py on the *dense* probe grid (finer
than the grid used for training, so passing is not just memorising the probes).
A finite difference "passes" when its violation is <= tol (ln units).
"""

from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd
import torch

from ..common.physics import build_probe_grids, rule_violations

# (rjb, vs30, mw, fault[K,3]) numpy -> ln(Y) numpy [K, 1+P]
NumpyScenarioFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def physics_compliance(
    predict_fn: NumpyScenarioFn,
    periods_s: Sequence[float],
    tol: float = 1e-3,
    r_max: float = 300.0,
) -> pd.DataFrame:
    """
    Returns one row per rule: pass_rate (fraction of checked differences that satisfy
    the rule), n_checked and max_violation (ln units).
    """
    grids = build_probe_grids(r_max=r_max, dense=True)
    Y = {}
    for name, g in grids.items():
        y = predict_fn(g['rjb'], g['vs30'], g['mw'], g['fault'])
        Y[name] = torch.as_tensor(y, dtype=torch.float64).reshape(*g['shape'], y.shape[-1])
    viol = rule_violations(Y, grids, np.asarray(periods_s, dtype=float))

    rows = []
    for rule, v in viol.items():
        v = v.detach().cpu().numpy().ravel()
        if rule == 'P6_site_amplification':
            v = v[v != -1.0]                       # only entries where the rule applies
        thr = 0.0 if rule == 'P7_short_period_limit' else tol
        rows.append({'rule': rule, 'pass_rate': float(np.mean(v <= thr)),
                     'n_checked': int(v.size), 'max_violation': float(max(v.max(), 0.0))})
    return pd.DataFrame(rows)


def compliance_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Flattens a compliance table into {rule: pass_rate} plus the overall mean."""
    out = {r: float(p) for r, p in zip(df['rule'], df['pass_rate'])}
    out['mean_pass_rate'] = float(df['pass_rate'].mean())
    return out
