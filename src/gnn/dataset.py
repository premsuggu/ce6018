"""
Graph construction and data partitioning for the Seismic GNN.

One graph = one earthquake (EQID); nodes = recording stations of that event.

Records come from the shared cleaners in src/common/data.py, so the GNN sees exactly
the same records as TabNet. Graphs are built identically for NGA-West2 and India_ResP
(India has no station coordinates), which keeps the edge features consistent for
transfer learning:
  * neighbours : k nearest stations in (Rjb, Repi) space (Euclidean, km)
  * edge attrs : [|dRjb|, |dVs30|, |dRepi|]  (undirected, mean-reduced)
  * node feats : [Rjb, ln Rjb, Vs30, ln Vs30, Mw, fault_SS, fault_RS, fault_NM]
  * targets    : y_psa = ln PSA [N, P], y_pga = ln PGA [N, 1]
Events with a single station become edgeless graphs (the GNN then reduces to its
node-wise path), so every event can be used and test sets match TabNet's exactly.
"""

import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from ..common.data import clean_india, clean_nga
from ..common.features import CLASS_MEAN_VS30, NUM_PERIODS, PSA_COLS

NODE_FEATURES = ['Rjb', 'log_Rjb', 'Vs30', 'log_Vs30', 'Mw', 'fault_SS', 'fault_RS', 'fault_NM']
EDGE_FEATURES = ['dRjb', 'dVs30', 'dRepi']

# Full 111 PSA periods of the NGA-West2 flatfile (kept for reference / period intersection)
FULL_NGA_PSA_COLS = PSA_COLS + [
    'T4.200S', 'T4.400S', 'T4.600S', 'T4.800S', 'T5.000S', 'T5.500S',
    'T6.000S', 'T6.500S', 'T7.000S', 'T7.500S', 'T8.000S', 'T8.500S',
    'T9.000S', 'T9.500S', 'T10.000S', 'T11.000S', 'T12.000S', 'T13.000S',
    'T14.000S', 'T15.000S', 'T20.000S',
]


def get_intersection_periods(
    india_resp_path: str = "dataset/India_ResP.csv",
    nga_flatfile_path: Optional[str] = None,
) -> List[str]:
    """Periods present in both India_ResP ('D_T0.01' style) and NGA-West2 ('T0.010S')."""
    if not os.path.exists(india_resp_path):
        return PSA_COLS
    df_ind = pd.read_csv(india_resp_path, nrows=1)
    ind = {f"T{float(c[3:]):.3f}S" for c in df_ind.columns if c.startswith("D_T")}
    if nga_flatfile_path and os.path.exists(nga_flatfile_path):
        df_nga = pd.read_excel(nga_flatfile_path, engine="calamine", nrows=1)
        nga = [c for c in df_nga.columns if c.startswith("T") and c.endswith("S")]
    else:
        nga = FULL_NGA_PSA_COLS
    return [p for p in nga if p in ind]


def _add_gnn_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['log_Rjb'] = np.log(df['Rjb'])
    df['log_Vs30'] = np.log(df['Vs30'])
    df['PGA (g)'] = df['PGA']          # alias used by older plotting code
    return df


def clean_nga_flatfile(df: pd.DataFrame, periods: Optional[List[str]] = None, clip_rjb: float = 0.01) -> pd.DataFrame:
    """Shared NGA screening (src/common/data.clean_nga) + natural-log GNN features."""
    return _add_gnn_columns(clean_nga(df, periods=periods, clip_rjb=clip_rjb))


def clean_india_resp(df: pd.DataFrame, periods: Optional[List[str]] = None, clip_rjb: float = 0.01) -> pd.DataFrame:
    """Shared India_ResP screening (src/common/data.clean_india) + natural-log GNN features."""
    out = _add_gnn_columns(clean_india(df, periods=periods, clip_rjb=clip_rjb))
    out['EvID'] = out['EQID']
    out['Stcode'] = out['station_id']
    return out


def build_graphs(
    dataframe: pd.DataFrame,
    periods: Optional[List[str]] = None,
    k: int = 4,
    min_stations: int = 1,
) -> List:
    """
    Converts a cleaned frame (GNN columns present) into a list of PyG Data graphs.
    See the module docstring for the graph definition.
    """
    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected

    periods = [c for c in (periods or PSA_COLS) if c in dataframe.columns]
    graphs = []
    for eqid, g in dataframe.groupby('EQID', sort=True):
        n = len(g)
        if n < min_stations:
            continue
        g = g.reset_index(drop=True)
        x = torch.tensor(g[NODE_FEATURES].to_numpy(dtype=np.float32))
        y_psa = torch.tensor(np.log(g[periods].to_numpy(dtype=float)), dtype=torch.float32)
        y_pga = torch.tensor(np.log(g['PGA'].to_numpy(dtype=float)), dtype=torch.float32).unsqueeze(1)

        rjb, repi, vs = (g[c].to_numpy(dtype=float) for c in ['Rjb', 'Repi', 'Vs30'])
        k_eff = min(k + 1, n)
        if n >= 2:
            coords = np.column_stack([rjb, repi])
            _, idx = NearestNeighbors(n_neighbors=k_eff).fit(coords).kneighbors(coords)
            src = np.repeat(np.arange(n), k_eff - 1)
            dst = idx[:, 1:].ravel()
            edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
            edge_attr = torch.tensor(np.column_stack([np.abs(rjb[src] - rjb[dst]),
                                                      np.abs(vs[src] - vs[dst]),
                                                      np.abs(repi[src] - repi[dst])]), dtype=torch.float32)
            edge_index, edge_attr = to_undirected(edge_index, edge_attr, num_nodes=n, reduce='mean')
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 3), dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y_psa=y_psa, y_pga=y_pga,
                    eq_id=int(eqid),
                    record_id=torch.tensor(g['record_id'].to_numpy(dtype=np.int64)),
                    station_id=g['station_id'].astype(str).tolist())
        data.y = y_psa
        graphs.append(data)
    return graphs


def build_seismic_graphs(dataframe: pd.DataFrame, k_neighbors: int = 4, min_stations: int = 1,
                         periods: Optional[List[str]] = None) -> List:
    """NGA-West2 graphs (alias of build_graphs, kept for API compatibility)."""
    return build_graphs(dataframe, periods=periods, k=k_neighbors, min_stations=min_stations)


def build_india_graphs(dataframe: pd.DataFrame, periods: Optional[List[str]] = None, k: int = 4,
                       min_stations_per_event: int = 1) -> List:
    """India_ResP graphs (alias of build_graphs, kept for API compatibility)."""
    df = dataframe if 'EQID' in dataframe.columns else dataframe.rename(columns={'EvID': 'EQID'})
    return build_graphs(df, periods=periods, k=k, min_stations=min_stations_per_event)


def split_graphs_by_events(graphs: List, split: Dict[str, List[int]]) -> Tuple[List, List, List]:
    """Partitions graphs with a shared event split {'train': [...], 'val': [...], 'test': [...]}."""
    parts = {name: set(int(e) for e in split[name]) for name in ['train', 'val', 'test']}
    pick = lambda name: [g for g in graphs if int(g.eq_id) in parts[name]]
    return pick('train'), pick('val'), pick('test')


def split_seismic_graphs(graph_dataset: List, train_ratio: float = 0.70, val_ratio: float = 0.15,
                         test_ratio: float = 0.15, seed: int = 42) -> Tuple[List, List, List]:
    """Random event-level split of a graph list (legacy helper; pipelines use shared splits)."""
    rng = random.Random(seed)
    shuffled = graph_dataset.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train, n_val = int(train_ratio * n), int(val_ratio * n)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def compute_normalization_stats(train_dataset: List) -> Dict[str, torch.Tensor]:
    """
    Mean / std of node features, edge attributes and targets from the training graphs only.
    A (near-)constant column gets std = 1 (as sklearn's StandardScaler does). Otherwise a
    flag that never varies in training, e.g. fault_NM in a regional fold with no normal
    events, would be divided by ~0 and explode for the first test record that has it.
    """
    cat = lambda attr: torch.cat([getattr(g, attr) for g in train_dataset], dim=0)
    safe_std = lambda t: torch.where(t.std(0) > 1e-6, t.std(0), torch.ones_like(t.std(0)))
    all_x, all_e, all_y, all_pga = cat('x'), cat('edge_attr'), cat('y_psa'), cat('y_pga')
    return {
        'x_mean': all_x.mean(0), 'x_std': safe_std(all_x),
        'e_mean': all_e.mean(0), 'e_std': safe_std(all_e),
        'y_mean': all_y.mean(0), 'y_std': safe_std(all_y),
        'y_pga_mean': all_pga.mean(0), 'y_pga_std': safe_std(all_pga),
    }


def create_dataloaders(train_dataset: List, val_dataset: List, test_dataset: List, batch_size: int = 32):
    from torch_geometric.loader import DataLoader
    return (DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
            DataLoader(test_dataset, batch_size=batch_size, shuffle=False))
