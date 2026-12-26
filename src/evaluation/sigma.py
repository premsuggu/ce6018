"""
Mixed-effects decomposition of GMM residuals into between-event (tau) and
within-event (phi) variability.

Model, fitted independently for every output column:
    r_es = c + eta_e + eps_es,    eta_e ~ N(0, tau^2),   eps_es ~ N(0, phi^2)
r_es is the ln residual (observed - predicted) of station s for event e.
Parameters are estimated by maximum likelihood with the EM algorithm, which is the
random-effects procedure of Abrahamson & Youngs (1992). Unlike plain event means,
it shrinks the event terms of sparsely recorded events toward zero, so tau is not
inflated by single-station events.
"""

from typing import Dict

import numpy as np


def mixed_effects_sigma(
    residuals: np.ndarray,
    event_ids: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> Dict[str, np.ndarray]:
    """
    residuals: [N] or [N, D] ln residuals; event_ids: [N].
    Returns dict with arrays of shape [D]: c (mean bias), tau, phi, sigma, and
    event_terms [E, D] (posterior means), within [N, D] residuals and the event order.
    """
    r = np.asarray(residuals, dtype=float)
    squeeze = r.ndim == 1
    if squeeze:
        r = r[:, None]
    events, inv = np.unique(np.asarray(event_ids), return_inverse=True)
    n_e = np.bincount(inv).astype(float)[:, None]          # [E, 1]

    c = r.mean(axis=0)
    total_var = r.var(axis=0) + 1e-12
    tau2 = 0.5 * total_var
    phi2 = 0.5 * total_var

    for _ in range(max_iter):
        dev = r - c
        sum_e = np.zeros((len(events), r.shape[1]))
        np.add.at(sum_e, inv, dev)
        denom = n_e * tau2 + phi2                           # [E, D]
        eta = tau2 * sum_e / denom                          # posterior mean of eta_e
        post_var = tau2 * phi2 / denom                      # posterior variance of eta_e

        c_new = (r - eta[inv]).mean(axis=0)
        within = r - c_new - eta[inv]
        phi2_new = (within ** 2 + post_var[inv]).mean(axis=0)
        tau2_new = (eta ** 2 + post_var).mean(axis=0)

        delta = np.max(np.abs(np.concatenate([tau2_new - tau2, phi2_new - phi2, c_new - c])))
        c, tau2, phi2 = c_new, np.maximum(tau2_new, 1e-12), np.maximum(phi2_new, 1e-12)
        if delta < tol:
            break

    sum_e = np.zeros((len(events), r.shape[1]))
    np.add.at(sum_e, inv, r - c)
    eta = tau2 * sum_e / (n_e * tau2 + phi2)
    within = r - c - eta[inv]
    res = {
        'c': c, 'tau': np.sqrt(tau2), 'phi': np.sqrt(phi2), 'sigma': np.sqrt(tau2 + phi2),
        'event_terms': eta, 'within': within, 'events': events,
    }
    if squeeze:
        for k in ['c', 'tau', 'phi', 'sigma']:
            res[k] = float(res[k][0])
        res['event_terms'] = res['event_terms'][:, 0]
        res['within'] = res['within'][:, 0]
    return res
