"""
Integration tests for the uniform predictor interface (TabNet / GNN) and the
model-agnostic comparison plots, on tiny untrained models and synthetic records.
"""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.common import PSA_COLS, target_matrix_ln
from src.evaluation import physics_compliance, score_predictions
from tests.common.test_physics import reference_gmm


@pytest.fixture(scope='module')
def frame():
    """Standardized records (as produced by src/common/data.py) for 12 events."""
    rng = np.random.default_rng(0)
    rows = []
    rid = 0
    for ev in range(12):
        n = [1, 3, 6][ev % 3]
        mw = 5.0 + 0.2 * ev
        for s in range(n):
            rjb = float(rng.uniform(2, 200))
            vs = float(rng.choice([250.0, 450.0, 800.0]))
            f = np.array([[1.0, 0.0, 0.0]])
            y = np.exp(reference_gmm(np.array([rjb]), np.array([vs]), np.array([mw]), f)[0])
            row = {'record_id': rid, 'EQID': ev, 'station_id': str(s), 'Mw': mw, 'Rjb': rjb, 'Repi': rjb + 5,
                   'Vs30': vs, 'fault_SS': 1.0, 'fault_RS': 0.0, 'fault_NM': 0.0, 'PGA': y[0]}
            row.update(dict(zip(PSA_COLS, y[1:])))
            rows.append(row)
            rid += 1
    return pd.DataFrame(rows)


class AnalyticPredictor:
    def predict_frame(self, df):
        f = df[['fault_SS', 'fault_RS', 'fault_NM']].to_numpy()
        return reference_gmm(df['Rjb'].to_numpy(), df['Vs30'].to_numpy(), df['Mw'].to_numpy(), f)

    def scenario(self, r, v, m, f):
        return reference_gmm(np.asarray(r, float), np.asarray(v, float), np.asarray(m, float), np.asarray(f, float))


def test_gnn_predictor_preserves_row_order_and_handles_single_station_events(frame):
    from src.gnn.dataset import _add_gnn_columns, build_graphs, compute_normalization_stats
    from src.gnn.model import SeismicGNN
    from src.pipelines.predictors import GNNPredictor
    graphs = build_graphs(_add_gnn_columns(frame), PSA_COLS, k=2)
    assert sum(g.num_nodes for g in graphs) == len(frame)
    assert any(g.edge_index.shape[1] == 0 for g in graphs)          # single-station event kept
    ns = compute_normalization_stats(graphs)
    model = SeismicGNN(hidden1=8, hidden2=4, num_outputs=90, x_mean=ns['x_mean'], x_std=ns['x_std'],
                       e_mean=ns['e_mean'], e_std=ns['e_std'])
    pred = GNNPredictor(model, ns, k_neighbors=2, device='cpu')
    full = pred.predict_frame(frame)
    shuffled = frame.sample(frac=1.0, random_state=1)
    assert np.allclose(pred.predict_frame(shuffled), full[shuffled.index.to_numpy()], atol=1e-5)
    assert pred.scenario(np.array([10.0]), np.array([500.0]), np.array([6.0]), np.array([[1, 0, 0.]])).shape == (1, 91)


def test_tabnet_predictor_matches_scenario_path(frame):
    from src.pipelines.predictors import TabNetPredictor
    from src.tabnet.model import build_tabnet_regressor
    model = build_tabnet_regressor({'n_d': 8, 'n_a': 8, 'n_steps': 2}, input_dim=8, output_dim=91, device='cpu')
    X = np.column_stack([frame['Rjb'], np.log10(frame['Rjb']), frame['Vs30'], np.log10(frame['Vs30']), frame['Mw'],
                         frame[['fault_SS', 'fault_RS', 'fault_NM']]])
    sx = StandardScaler().fit(X)
    sy = StandardScaler().fit(np.log10(frame[['PGA'] + PSA_COLS].to_numpy()))
    pred = TabNetPredictor(model, sx, sy, device='cpu')
    a = pred.predict_frame(frame)
    b = pred.scenario(frame['Rjb'], frame['Vs30'], frame['Mw'], frame[['fault_SS', 'fault_RS', 'fault_NM']].to_numpy())
    assert np.allclose(a, b, atol=1e-4)


def test_comparison_plots_run(frame, tmp_path):
    from src.plotting import comparison as C
    preds = {'A': AnalyticPredictor(), 'B': AnalyticPredictor()}
    y = target_matrix_ln(frame)
    p = preds['A'].predict_frame(frame)
    s = score_predictions(y, p + 0.1, frame['EQID'].to_numpy(), PSA_COLS)
    assert s['psa_rmse_ln'] == pytest.approx(0.1, abs=1e-6)
    figs = [
        C.plot_attenuation_models(preds, frame, targets=('PGA', 1.0), save_path=tmp_path / 'att.png'),
        C.plot_spectra_sensitivity(preds),
        C.plot_metric_spectra({'A': s['per_output']}),
        C.plot_physics_audit({'A': physics_compliance(preds['A'].scenario, C.T_S)}),
        C.plot_obs_vs_pred(y, {'A': p}),
        C.plot_residual_trends(frame, {'A': y - p}),
        C.plot_cv_methods(pd.DataFrame({'family': ['x'] * 4, 'method': ['zeroshot', 'offset', 'scratch', 'transfer'],
                                        'psa_rmse_ln': [1, 0.9, 0.8, 0.7], 'psa_r2_per_period': [0, .2, .3, .4],
                                        'pga_r2': [0, .1, .2, .3]})),
    ]
    assert (tmp_path / 'att.png').exists()
    for f in figs:
        plt.close(f)
