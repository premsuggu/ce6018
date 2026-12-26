"""
Model-agnostic scoring used for every model comparison.

Conventions (identical for TabNet and the GNN):
  * inputs are natural-log values, outputs ordered [PGA, PSA(T1) ... PSA(TP)]
  * residual / bias = observed - predicted
  * RMSE reported in ln units and in log10 units (= ln / ln 10)
  * two R^2 definitions:
      - r2_per_period: R^2 computed per output and averaged (skill at each period)
      - r2_pooled: all records x periods treated as one sample (also rewards the
        average spectral shape, so it is always higher)
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .sigma import mixed_effects_sigma

LN10 = np.log(10.0)


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float('nan')


def score_predictions(
    y_true_ln: np.ndarray,
    y_pred_ln: np.ndarray,
    event_ids: Optional[np.ndarray] = None,
    periods: Optional[List[str]] = None,
) -> Dict:
    """
    Scores ln predictions. Returns a flat summary dict plus a per-output DataFrame
    under key 'per_output' (columns: output, period_s, rmse_ln, bias_ln, r2, tau, phi, sigma).
    """
    y = np.asarray(y_true_ln, dtype=float)
    p = np.asarray(y_pred_ln, dtype=float)
    res = y - p
    D = y.shape[1]
    names = ['PGA'] + list(periods if periods is not None else [f'T{i}' for i in range(D - 1)])
    t_s = [0.0] + [float(str(c).strip('TtSs')) if periods is not None else np.nan for c in names[1:]]

    rows = []
    for j in range(D):
        rows.append({'output': names[j], 'period_s': t_s[j],
                     'rmse_ln': float(np.sqrt(np.mean(res[:, j] ** 2))),
                     'bias_ln': float(np.mean(res[:, j])),
                     'r2': _r2(y[:, j], p[:, j])})
    per = pd.DataFrame(rows)

    if event_ids is not None:
        sig = mixed_effects_sigma(res, event_ids)
        per['tau'], per['phi'], per['sigma'] = sig['tau'], sig['phi'], sig['sigma']

    psa_y, psa_p = y[:, 1:], p[:, 1:]
    psa_rmse = float(np.sqrt(np.mean((psa_y - psa_p) ** 2)))
    pga_rmse = float(per.loc[0, 'rmse_ln'])
    out = {
        'n_records': int(len(y)),
        'n_events': int(len(np.unique(event_ids))) if event_ids is not None else None,
        'psa_rmse_ln': psa_rmse,
        'psa_rmse_log10': psa_rmse / LN10,
        'psa_bias_ln': float(np.mean(psa_y - psa_p)),
        'psa_r2_per_period': float(per['r2'].iloc[1:].mean()),
        'psa_r2_pooled': _r2(psa_y.ravel(), psa_p.ravel()),
        'pga_rmse_ln': pga_rmse,
        'pga_rmse_log10': pga_rmse / LN10,
        'pga_bias_ln': float(per.loc[0, 'bias_ln']),
        'pga_r2': float(per.loc[0, 'r2']),
        'per_output': per,
    }
    if event_ids is not None:
        out.update({
            'pga_tau': float(per.loc[0, 'tau']), 'pga_phi': float(per.loc[0, 'phi']),
            'pga_sigma': float(per.loc[0, 'sigma']),
            'psa_tau_mean': float(per['tau'].iloc[1:].mean()),
            'psa_phi_mean': float(per['phi'].iloc[1:].mean()),
            'psa_sigma_mean': float(per['sigma'].iloc[1:].mean()),
        })
    return out


def paired_bootstrap(
    y_true_ln: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    event_ids: np.ndarray,
    outputs: slice = slice(1, None),
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired bootstrap over *events* of RMSE(a) - RMSE(b) on the same records.
    Resampling events (not records) respects the within-event correlation of residuals.
    Returns the observed difference, a 95 % interval and P(diff < 0) (= a better than b).
    """
    ev, inv = np.unique(np.asarray(event_ids), return_inverse=True)
    se_a = ((y_true_ln - pred_a)[:, outputs] ** 2).mean(axis=1)
    se_b = ((y_true_ln - pred_b)[:, outputs] ** 2).mean(axis=1)
    sum_a, sum_b = np.bincount(inv, se_a), np.bincount(inv, se_b)
    cnt = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, len(ev), len(ev)), minlength=len(ev))
        n = (w * cnt).sum()
        diffs[i] = np.sqrt((w * sum_a).sum() / n) - np.sqrt((w * sum_b).sum() / n)
    obs = float(np.sqrt(se_a.mean()) - np.sqrt(se_b.mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {'rmse_diff': obs, 'ci_low': float(lo), 'ci_high': float(hi), 'p_a_better': float(np.mean(diffs < 0))}


def summary_row(scores: Dict, label: str) -> Dict:
    """Drops the per-output frame so scores can be tabulated side by side."""
    row = {'model': label}
    row.update({k: v for k, v in scores.items() if k != 'per_output'})
    return row
