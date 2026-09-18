"""
Dataset preparation, screening, and spatial graph construction for Seismic GNN.
Reference: others/gnn/GNN.ipynb
"""

import os
import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

EARTH_RADIUS_KM = 6371.0

# Full 111 pseudo-spectral acceleration (PSA) periods in NGA-West2 flatfile
FULL_NGA_PSA_COLS = [
    'T0.010S', 'T0.020S', 'T0.022S', 'T0.025S', 'T0.029S', 'T0.030S',
    'T0.032S', 'T0.035S', 'T0.036S', 'T0.040S', 'T0.042S', 'T0.044S',
    'T0.045S', 'T0.046S', 'T0.048S', 'T0.050S', 'T0.055S', 'T0.060S',
    'T0.065S', 'T0.067S', 'T0.070S', 'T0.075S', 'T0.080S', 'T0.085S',
    'T0.090S', 'T0.095S', 'T0.100S', 'T0.110S', 'T0.120S', 'T0.130S',
    'T0.133S', 'T0.140S', 'T0.150S', 'T0.160S', 'T0.170S', 'T0.180S',
    'T0.190S', 'T0.200S', 'T0.220S', 'T0.240S', 'T0.250S', 'T0.260S',
    'T0.280S', 'T0.290S', 'T0.300S', 'T0.320S', 'T0.340S', 'T0.350S',
    'T0.360S', 'T0.380S', 'T0.400S', 'T0.420S', 'T0.440S', 'T0.450S',
    'T0.460S', 'T0.480S', 'T0.500S', 'T0.550S', 'T0.600S', 'T0.650S',
    'T0.667S', 'T0.700S', 'T0.750S', 'T0.800S', 'T0.850S', 'T0.900S',
    'T0.950S', 'T1.000S', 'T1.100S', 'T1.200S', 'T1.300S', 'T1.400S',
    'T1.500S', 'T1.600S', 'T1.700S', 'T1.800S', 'T1.900S', 'T2.000S',
    'T2.200S', 'T2.400S', 'T2.500S', 'T2.600S', 'T2.800S', 'T3.000S',
    'T3.200S', 'T3.400S', 'T3.500S', 'T3.600S', 'T3.800S', 'T4.000S',
    'T4.200S', 'T4.400S', 'T4.600S', 'T4.800S', 'T5.000S', 'T5.500S',
    'T6.000S', 'T6.500S', 'T7.000S', 'T7.500S', 'T8.000S', 'T8.500S',
    'T9.000S', 'T9.500S', 'T10.000S', 'T11.000S', 'T12.000S', 'T13.000S',
    'T14.000S', 'T15.000S', 'T20.000S',
]

# Standard 90 pseudo-spectral acceleration (PSA) periods (exact intersection of NGA-West2 and India_ResP)
PSA_COLS = [
    'T0.010S', 'T0.020S', 'T0.022S', 'T0.025S', 'T0.029S', 'T0.030S',
    'T0.032S', 'T0.035S', 'T0.036S', 'T0.040S', 'T0.042S', 'T0.044S',
    'T0.045S', 'T0.046S', 'T0.048S', 'T0.050S', 'T0.055S', 'T0.060S',
    'T0.065S', 'T0.067S', 'T0.070S', 'T0.075S', 'T0.080S', 'T0.085S',
    'T0.090S', 'T0.095S', 'T0.100S', 'T0.110S', 'T0.120S', 'T0.130S',
    'T0.133S', 'T0.140S', 'T0.150S', 'T0.160S', 'T0.170S', 'T0.180S',
    'T0.190S', 'T0.200S', 'T0.220S', 'T0.240S', 'T0.250S', 'T0.260S',
    'T0.280S', 'T0.290S', 'T0.300S', 'T0.320S', 'T0.340S', 'T0.350S',
    'T0.360S', 'T0.380S', 'T0.400S', 'T0.420S', 'T0.440S', 'T0.450S',
    'T0.460S', 'T0.480S', 'T0.500S', 'T0.550S', 'T0.600S', 'T0.650S',
    'T0.667S', 'T0.700S', 'T0.750S', 'T0.800S', 'T0.850S', 'T0.900S',
    'T0.950S', 'T1.000S', 'T1.100S', 'T1.200S', 'T1.300S', 'T1.400S',
    'T1.500S', 'T1.600S', 'T1.700S', 'T1.800S', 'T1.900S', 'T2.000S',
    'T2.200S', 'T2.400S', 'T2.500S', 'T2.600S', 'T2.800S', 'T3.000S',
    'T3.200S', 'T3.400S', 'T3.500S', 'T3.600S', 'T3.800S', 'T4.000S',
]
NUM_PERIODS = len(PSA_COLS)


def get_intersection_periods(
    india_resp_path: str = "dataset/India_ResP.csv",
    nga_flatfile_path: Optional[str] = None,
) -> List[str]:
    """
    Computes the exact intersection of spectral periods between India_ResP and NGA-West2 datasets.
    Maps India_ResP column names ('D_T0.01', etc.) to standard NGA period names ('T0.010S').
    Returns sorted list of matching period strings (e.g. 90 periods from T0.010S to T4.000S).
    """
    if not os.path.exists(india_resp_path):
        return PSA_COLS

    df_ind = pd.read_csv(india_resp_path, nrows=1)
    ind_dt = [c for c in df_ind.columns if c.startswith("D_T")]
    ind_periods = {f"T{float(c[3:]):.3f}S" for c in ind_dt}

    if nga_flatfile_path and os.path.exists(nga_flatfile_path):
        df_nga = pd.read_excel(nga_flatfile_path, engine="calamine", nrows=1)
        nga_psa = [c for c in df_nga.columns if c.startswith("T") and c.endswith("S")]
    else:
        nga_psa = FULL_NGA_PSA_COLS

    intersection = [p for p in nga_psa if p in ind_periods]
    return intersection


def clean_nga_flatfile(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """
    Cleans raw NGA-West2 flatfile data according to the screening rules in others/gnn/GNN.ipynb.

    Screening criteria:
    - Drops sentinel value -999 and NaNs for all core features and target columns.
    - Physical boundaries: 4.0 <= Mw <= 7.9, 0 <= Rjb <= 1000 km.
    - Strict positivity: ClstD > 0, PGA > 0, PGV > 0, Vs30 > 0, PSA periods > 0.
    - Fault mechanism encoding: Strike-Slip (SS), Normal (NM), Reverse (RS).
    - Log transforms: natural log ln(Rjb), ln(Vs30).
    """
    if periods is None:
        periods = [c for c in PSA_COLS if c in df.columns]

    eqid_col = 'EQID'
    mw_col = 'Earthquake Magnitude'
    rjb_col = 'Joyner-Boore Dist. (km)'
    rrup_col = 'ClstD (km)'
    vs30_col = 'Vs30 (m/s) selected for analysis'
    lat_col = 'Station Latitude'
    lon_col = 'Station Longitude'
    pga_col = 'PGA (g)'
    pgv_col = 'PGV (cm/sec)'
    fault_col = 'Mechanism Based on Rake Angle'

    required_cols = [
        eqid_col, mw_col, rjb_col, rrup_col, vs30_col,
        lat_col, lon_col, pga_col, pgv_col, fault_col,
    ] + periods

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in NGA flatfile: {missing}")

    df_clean = df.copy()

    # Rule 1: Convert numeric core columns, strip -999/NaN
    numeric_cols_to_check = [mw_col, rjb_col, rrup_col, vs30_col, pga_col, pgv_col]
    for col in numeric_cols_to_check:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean = df_clean[(df_clean[col] != -999) & (df_clean[col].notna())]

    # Rule 2: Convert PSA columns to numeric; drop rows where ANY PSA period is -999/NaN/zero
    for col in periods:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean = df_clean[(df_clean[col] != -999) & (df_clean[col].notna()) & (df_clean[col] > 0)]

    # Rule 3: Validate coordinates
    df_clean[lat_col] = pd.to_numeric(df_clean[lat_col], errors='coerce')
    df_clean[lon_col] = pd.to_numeric(df_clean[lon_col], errors='coerce')
    df_clean = df_clean[df_clean[lat_col].notna() & df_clean[lon_col].notna()]

    # Rule 4: Remove -999 fault type
    df_clean = df_clean[(df_clean[fault_col] != -999) & (df_clean[fault_col] != '-999')]

    # Rule 5: Physical range constraints
    df_clean = df_clean[(df_clean[mw_col] >= 4.0) & (df_clean[mw_col] <= 7.9)]
    df_clean = df_clean[(df_clean[rjb_col] >= 0) & (df_clean[rjb_col] <= 1000.0)]

    # Rule 6: Strict positivity for log transforms
    df_clean = df_clean[
        (df_clean[rrup_col] > 0) &
        (df_clean[pga_col] > 0) &
        (df_clean[pgv_col] > 0) &
        (df_clean[vs30_col] > 0)
    ]

    # Create short alias columns
    df_clean = df_clean.rename(columns={
        mw_col: 'Mw',
        rjb_col: 'Rjb',
        vs30_col: 'Vs30',
        lat_col: 'Station_Lat',
        lon_col: 'Station_Lon',
    }).copy()

    # Clamp Rjb to avoid ln(0) singularity
    df_clean['Rjb'] = df_clean['Rjb'].clip(lower=clip_rjb)

    # Natural logarithm transforms
    df_clean['log_Rjb'] = np.log(df_clean['Rjb'])
    df_clean['log_Vs30'] = np.log(df_clean['Vs30'])

    # One-hot encode fault mechanism:
    # 1: Strike-Slip (SS), 2: Normal (NM), 3: Reverse (RS)
    fault_raw = pd.to_numeric(df_clean[fault_col], errors='coerce').fillna(0)
    df_clean['fault_SS'] = (fault_raw == 1).astype(float)
    df_clean['fault_NM'] = (fault_raw == 2).astype(float)
    df_clean['fault_RS'] = (fault_raw == 3).astype(float)

    return df_clean.reset_index(drop=True)


def build_seismic_graphs(
    dataframe: pd.DataFrame,
    k_neighbors: int = 4,
    min_stations: int = 4,
    periods: Optional[List[str]] = None,
) -> List:
    """
    Converts cleaned tabular seismic records into a list of PyTorch Geometric Data objects.
    Each graph represents one earthquake event.
    Nodes = recording stations.
    Edges = KNN spatial connections computed via Haversine metric.

    Node features (8D): [Rjb, log_Rjb, Vs30, log_Vs30, Mw, fault_SS, fault_RS, fault_NM]
    Edge features (3D): [ΔRjb, ΔVs30, D_haversine_km]
    Target Y_psa: ln(PSA) for all periods [N, NUM_PERIODS]
    Target Y_pga: ln(PGA) [N, 1]
    """
    if periods is None:
        periods = [c for c in PSA_COLS if c in dataframe.columns]

    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected

    dataset = []

    for eqid, group in dataframe.groupby('EQID'):
        if len(group) < min_stations:
            continue

        group_reset = group.reset_index(drop=True)

        # 1. Node Features X: [Rjb, log_Rjb, Vs30, log_Vs30, Mw, fault_SS, fault_RS, fault_NM]
        node_features = group_reset[[
            'Rjb', 'log_Rjb', 'Vs30', 'log_Vs30', 'Mw',
            'fault_SS', 'fault_RS', 'fault_NM'
        ]].values
        x = torch.tensor(node_features, dtype=torch.float32)

        # 2a. Target Y_psa: ln(PSA), shape [N, NUM_PERIODS]
        psa_vals = group_reset[periods].values
        y_psa = torch.tensor(np.log(psa_vals), dtype=torch.float32)

        # 2b. Target Y_pga: ln(PGA), shape [N, 1]
        pga_vals = group_reset['PGA (g)'].values
        y_pga = torch.tensor(np.log(pga_vals), dtype=torch.float32).unsqueeze(1)

        # 3. Spatial Edges via KNN (Haversine metric)
        coords_rad = np.radians(group_reset[['Station_Lat', 'Station_Lon']].values)
        k = min(k_neighbors + 1, len(group_reset))
        nbrs = NearestNeighbors(n_neighbors=k, metric='haversine').fit(coords_rad)
        distances_rad, indices = nbrs.kneighbors(coords_rad)

        edge_list = []
        edge_attr_list = []

        rjb_vals = group_reset['Rjb'].values
        vs30_vals = group_reset['Vs30'].values

        # 4. Edge Features E: [ΔRjb, ΔVs30, D_haversine_km]
        for i in range(len(group_reset)):
            for j_off in range(1, k):  # Skip self-loop
                nbr = indices[i, j_off]
                edge_list.append([i, nbr])

                delta_rjb = abs(rjb_vals[i] - rjb_vals[nbr])
                delta_vs30 = abs(vs30_vals[i] - vs30_vals[nbr])
                d_haversine_km = distances_rad[i, j_off] * EARTH_RADIUS_KM

                edge_attr_list.append([delta_rjb, delta_vs30, d_haversine_km])

        # 5. Tensor conversion & Undirected reduction
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)

        edge_index, edge_attr = to_undirected(
            edge_index, edge_attr, num_nodes=len(group_reset), reduce='mean'
        )

        st_ids = (
            group_reset['Station ID  No.'].values
            if 'Station ID  No.' in group_reset.columns
            else np.arange(len(group_reset))
        )

        # 6. Assemble PyG Data object
        graph_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_psa=y_psa,
            y_pga=y_pga,
            eq_id=eqid,
            station_id=st_ids,
        )
        # Retain y = y_psa for standard PyG conventions
        graph_data.y = y_psa

        dataset.append(graph_data)

    return dataset


def split_seismic_graphs(
    graph_dataset: List,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """
    Splits graph dataset into train, validation, and test sets strictly at the event level.
    """
    rng = random.Random(seed)
    shuffled = graph_dataset.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)

    train_dataset = shuffled[:n_train]
    val_dataset = shuffled[n_train: n_train + n_val]
    test_dataset = shuffled[n_train + n_val:]

    return train_dataset, val_dataset, test_dataset


def compute_normalization_stats(train_dataset: List) -> Dict[str, torch.Tensor]:
    """
    Computes mean and standard deviation for node features, edge attributes,
    and targets (PSA and PGA) strictly from the training dataset.
    """
    all_x = torch.cat([g.x for g in train_dataset], dim=0)
    all_e = torch.cat([g.edge_attr for g in train_dataset], dim=0)
    all_y = torch.cat([g.y_psa for g in train_dataset], dim=0)
    all_pga = torch.cat([g.y_pga for g in train_dataset], dim=0)

    stats = {
        'x_mean': all_x.mean(dim=0),
        'x_std': all_x.std(dim=0) + 1e-8,
        'e_mean': all_e.mean(dim=0),
        'e_std': all_e.std(dim=0) + 1e-8,
        'y_mean': all_y.mean(dim=0),
        'y_std': all_y.std(dim=0) + 1e-8,
        'y_pga_mean': all_pga.mean(dim=0),
        'y_pga_std': all_pga.std(dim=0) + 1e-8,
    }
    return stats


def create_dataloaders(
    train_dataset: List,
    val_dataset: List,
    test_dataset: List,
    batch_size: int = 32,
):
    """
    Creates PyTorch Geometric DataLoaders for batched graph training.
    """
    from torch_geometric.loader import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# NEHRP Site Class median Vs30 values (used across TabNet and GNN transfer learning)
CLASS_MEAN_VS30: Dict[str, float] = {
    'A': 1500.0,
    'B': 1067.7,
    'C': 523.1,
    'D': 254.6,
    'E': 150.0,
}


def clean_india_resp(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """
    Cleans and standardizes regional Himalayan/Indian ground motion records (dataset/India_ResP.csv).
    Harmonizes columns and transforms to match the SeismicGNN input and target conventions.

    Features generated:
    - EvID: Earthquake event ID
    - Stcode: Station code
    - Mw: Earthquake magnitude (from 'M')
    - Rjb: Joyner-Boore distance in km (clipped at >= clip_rjb)
    - Repi: Epicentral distance in km
    - Vs30: Site velocity proxy mapped from 'Vs30Sc' using CLASS_MEAN_VS30
    - log_Rjb: Natural log ln(Rjb)
    - log_Vs30: Natural log ln(Vs30)
    - fault_SS, fault_RS, fault_NM: One-hot mechanism indicators from 'FM_Type'
    - ln(PGA): Natural log of Peak Ground Acceleration
    - ln(PSA) for each period in periods (mapped from 'D_T...' to 'T...S')
    """
    if periods is None:
        periods = PSA_COLS

    df_clean = df.copy()

    # Required core features
    core_cols = ['EvID', 'M', 'RJB', 'Repi', 'Vs30Sc', 'FM_Type', 'PGA']
    df_clean = df_clean.dropna(subset=core_cols).reset_index(drop=True)

    # Filter strictly positive physical values
    df_clean = df_clean[
        (df_clean['M'] >= 3.0) &
        (df_clean['RJB'] >= 0.0) &
        (df_clean['Repi'] > 0.0) &
        (df_clean['PGA'] > 0.0)
    ].reset_index(drop=True)

    # Harmonize column names
    df_clean['Mw'] = df_clean['M'].astype(float)
    df_clean['Rjb'] = df_clean['RJB'].astype(float).clip(lower=clip_rjb)
    df_clean['Repi'] = df_clean['Repi'].astype(float)
    df_clean['PGA (g)'] = df_clean['PGA'].astype(float)

    # Map soil site class to continuous Vs30 proxy
    df_clean['Vs30'] = df_clean['Vs30Sc'].astype(str).str.strip().str.upper().str[0].map(
        lambda c: CLASS_MEAN_VS30.get(c, 760.0)
    ).astype(float)

    # Log transforms (natural log)
    df_clean['log_Rjb'] = np.log(df_clean['Rjb'])
    df_clean['log_Vs30'] = np.log(df_clean['Vs30'])

    # Fault mechanism mapping:
    # 'Thrust' -> Reverse (RS)
    # 'Strike-slip' -> Strike-Slip (SS)
    # 'Normal (down-dip extension)' -> Normal (NM)
    # 'Oblique-Thrust (Reverse+SS)' -> RS=0.5, SS=0.5
    fm_str = df_clean['FM_Type'].astype(str).str.strip().str.lower()
    df_clean['fault_RS'] = fm_str.apply(
        lambda s: 1.0 if 'thrust' in s and 'oblique' not in s else (0.5 if 'oblique' in s else 0.0)
    )
    df_clean['fault_SS'] = fm_str.apply(
        lambda s: 1.0 if 'strike' in s else (0.5 if 'oblique' in s else 0.0)
    )
    df_clean['fault_NM'] = fm_str.apply(
        lambda s: 1.0 if 'normal' in s else 0.0
    )

    # Map period columns ('D_T0.01' -> 'T0.010S', etc.)
    dt_cols = [c for c in df_clean.columns if c.startswith('D_T')]
    rename_dt = {c: f"T{float(c[3:]):.3f}S" for c in dt_cols}
    df_clean = df_clean.rename(columns=rename_dt)

    # Ensure all target periods are present and strictly positive
    available_periods = [p for p in periods if p in df_clean.columns]
    for p in available_periods:
        df_clean = df_clean[df_clean[p] > 0]

    df_clean = df_clean.reset_index(drop=True)
    return df_clean


def build_india_graphs(
    dataframe: pd.DataFrame,
    periods: Optional[List[str]] = None,
    k: int = 4,
    min_stations_per_event: int = 4,
) -> List:
    """
    Compiles cleaned Himalayan/Indian flatfile records into event-level PyG spatial graphs.
    Each graph represents one earthquake event ('EvID').
    Nodes are recording stations capturing that event.
    Spatial edges are constructed using k-Nearest Neighbors on station rupture distance coordinates.
    Edge attributes (3D): [|ΔRjb|, |ΔVs30|, |ΔRepi|], matching the pre-trained SeismicGNN edge format.
    """
    if periods is None:
        periods = [c for c in PSA_COLS if c in dataframe.columns]

    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected

    dataset = []

    for evid, group in dataframe.groupby('EvID'):
        if len(group) < min_stations_per_event:
            continue

        group_reset = group.reset_index(drop=True)
        n_stations = len(group_reset)

        # 1. Node Features X (8D): [Rjb, log_Rjb, Vs30, log_Vs30, Mw, fault_SS, fault_RS, fault_NM]
        node_features = group_reset[[
            'Rjb', 'log_Rjb', 'Vs30', 'log_Vs30', 'Mw',
            'fault_SS', 'fault_RS', 'fault_NM'
        ]].values
        x = torch.tensor(node_features, dtype=torch.float32)

        # 2. Targets: ln(PSA) [N, NUM_PERIODS] and ln(PGA) [N, 1]
        psa_values = group_reset[periods].values.astype(float)
        pga_values = group_reset['PGA'].values.astype(float).reshape(-1, 1)

        y_psa = torch.tensor(np.log(psa_values), dtype=torch.float32)
        y_pga = torch.tensor(np.log(pga_values), dtype=torch.float32)

        # 3. Spatial Topology: KNN on distance coordinates (Rjb, Repi)
        rjb_vals = group_reset['Rjb'].values
        repi_vals = group_reset['Repi'].values
        vs30_vals = group_reset['Vs30'].values

        coords = np.column_stack([rjb_vals, repi_vals])
        k_eff = min(k + 1, n_stations)

        nbrs = NearestNeighbors(n_neighbors=k_eff, metric='euclidean').fit(coords)
        distances, indices = nbrs.kneighbors(coords)

        edge_list = []
        edge_attr_list = []

        for i in range(n_stations):
            for j_off in range(1, k_eff):  # Skip self-loop
                nbr = indices[i, j_off]
                edge_list.append([i, nbr])

                delta_rjb = abs(rjb_vals[i] - rjb_vals[nbr])
                delta_vs30 = abs(vs30_vals[i] - vs30_vals[nbr])
                delta_repi = abs(repi_vals[i] - repi_vals[nbr])

                edge_attr_list.append([delta_rjb, delta_vs30, delta_repi])

        # 4. Undirected conversion
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float32)

        edge_index, edge_attr = to_undirected(
            edge_index, edge_attr, num_nodes=n_stations, reduce='mean'
        )

        st_ids = (
            group_reset['Stcode'].values
            if 'Stcode' in group_reset.columns
            else np.arange(n_stations)
        )

        # 5. Assemble Data object
        graph_data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_psa=y_psa,
            y_pga=y_pga,
            eq_id=evid,
            station_id=st_ids,
        )
        graph_data.y = y_psa
        dataset.append(graph_data)

    return dataset
