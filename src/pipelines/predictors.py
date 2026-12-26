"""
Uniform prediction interface over TabNet and the GNN.

Both wrappers expose:
  predict_frame(df)                 -> ln(Y) [N, 1 + P] for the records of a cleaned frame
                                       (row order preserved)
  scenario(rjb, vs30, mw, fault)    -> ln(Y) [K, 1 + P] for synthetic scenarios (numpy),
                                       used by the physics audit and plots
so every comparison goes through exactly the same code path.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..common.features import PSA_COLS
from ..gnn.dataset import build_graphs
from ..gnn.loss import gnn_scenario_fn
from ..gnn.metrics import predict_gnn
from ..tabnet.dataset import FEATURE_COLS
from ..tabnet.loss import tabnet_scenario_fn

LN10 = float(np.log(10.0))


class TabNetPredictor:
    def __init__(self, model, scaler_X, scaler_y, periods: Optional[List[str]] = None, device: Optional[str] = None):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.periods = list(periods or PSA_COLS)
        # Default to the device the TabNet model was built on: pytorch-tabnet keeps its
        # group_attention_matrix as a plain tensor (not a buffer), so moving the network to
        # another device afterwards leaves that matrix behind.
        self.device = device or str(getattr(model, 'device', None) or ('cuda' if torch.cuda.is_available() else 'cpu'))
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device).unsqueeze(0)
        self._stats = (t(scaler_X.mean_), t(scaler_X.scale_), t(scaler_y.mean_), t(scaler_y.scale_))

    def _net(self):
        net = self.model.network.to(self.device)
        net.eval()
        return net

    def predict_frame(self, df: pd.DataFrame) -> np.ndarray:
        x = df.copy()
        if 'log10_Rjb' not in x.columns:
            x['log10_Rjb'], x['log10_Vs30'] = np.log10(x['Rjb']), np.log10(x['Vs30'])
        X = self.scaler_X.transform(x[FEATURE_COLS].to_numpy(dtype=np.float32)).astype(np.float32)
        net, outs = self._net(), []
        with torch.no_grad():
            for i in range(0, len(X), 4096):
                o = net(torch.tensor(X[i:i + 4096], device=self.device))
                outs.append((o[0] if isinstance(o, tuple) else o).cpu().numpy())
        return self.scaler_y.inverse_transform(np.vstack(outs)) * LN10

    def scenario(self, rjb, vs30, mw, fault) -> np.ndarray:
        fn = tabnet_scenario_fn(self._net(), *self._stats)
        a = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
        with torch.no_grad():
            return fn(a(rjb), a(vs30), a(mw), a(fault)).cpu().numpy().astype(float)


class GNNPredictor:
    def __init__(self, model, norm_stats: Dict[str, torch.Tensor], periods: Optional[List[str]] = None,
                 k_neighbors: int = 4, device: Optional[str] = None):
        self.model = model
        self.norm_stats = norm_stats
        self.periods = list(periods or PSA_COLS)
        self.k = k_neighbors
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    def predict_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Builds event graphs from the frame, predicts, and returns rows in the frame's order."""
        from torch_geometric.loader import DataLoader
        g = df.copy()
        if 'log_Rjb' not in g.columns:
            g['log_Rjb'], g['log_Vs30'] = np.log(g['Rjb']), np.log(g['Vs30'])
        g['record_id'] = np.arange(len(g))           # positional ids -> exact re-ordering
        graphs = build_graphs(g, periods=self.periods, k=self.k)
        out = predict_gnn(self.model, DataLoader(graphs, batch_size=32), self.norm_stats, device=self.device)
        pred = np.empty_like(out['y_pred_ln'])
        pred[out['record_id']] = out['y_pred_ln']
        return pred

    def scenario(self, rjb, vs30, mw, fault) -> np.ndarray:
        self.model.to(self.device).eval()
        fn = gnn_scenario_fn(self.model, self.norm_stats)
        a = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
        with torch.no_grad():
            return fn(a(rjb), a(vs30), a(mw), a(fault)).cpu().numpy().astype(float)


class OffsetPredictor:
    """Wraps a predictor and adds a constant per-output ln offset (regional bias correction)."""

    def __init__(self, base, offset: np.ndarray):
        self.base, self.offset = base, np.asarray(offset)

    def predict_frame(self, df):
        return self.base.predict_frame(df) + self.offset

    def scenario(self, *args):
        return self.base.scenario(*args) + self.offset
