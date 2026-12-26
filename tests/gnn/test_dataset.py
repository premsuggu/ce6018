"""
Unit and integration tests for GNN dataset preparation and screening.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.gnn.dataset import (
    PSA_COLS,
    clean_nga_flatfile,
    split_seismic_graphs,
)


@pytest.fixture
def mock_raw_flatfile():
    """Generates a small mock flatfile with valid and invalid records."""
    data = {
        'EQID': [1, 1, 1, 1, 2, 2, 2, 2, 3],
        'Earthquake Magnitude': [6.0, 6.0, 6.0, 6.0, 7.0, 7.0, 7.0, 7.0, 3.5],  # 3.5 < 4.0 should be dropped
        'Joyner-Boore Dist. (km)': [10.0, 20.0, 0.0, 40.0, 15.0, 25.0, -999, 45.0, 10.0],  # -999 should be dropped
        'ClstD (km)': [12.0, 22.0, 5.0, 42.0, 17.0, 27.0, 37.0, 47.0, 12.0],
        'Vs30 (m/s) selected for analysis': [400.0, 500.0, 600.0, 700.0, 350.0, 450.0, 550.0, 650.0, 400.0],
        'Station Latitude': [34.0, 34.1, 34.2, 34.3, 35.0, 35.1, 35.2, 35.3, 34.0],
        'Station Longitude': [-118.0, -118.1, -118.2, -118.3, -119.0, -119.1, -119.2, -119.3, -118.0],
        'PGA (g)': [0.15, 0.10, 0.25, 0.05, 0.30, 0.20, 0.15, 0.10, 0.05],
        'PGV (cm/sec)': [15.0, 10.0, 25.0, 5.0, 30.0, 20.0, 15.0, 10.0, 5.0],
        'Mechanism Based on Rake Angle': [0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 3.0, 4.0, 0.0],  # NGA: 0=SS,1=NM,2=RS,3=RO,4=NO
        'Record Sequence Number': list(range(1, 10)),
        'EpiD (km)': [12.0, 22.0, 5.0, 42.0, 17.0, 27.0, 37.0, 47.0, 12.0],
        'Station ID  No.': [101, 102, 103, 104, 201, 202, 203, 204, 301],
    }
    # Add dummy PSA columns
    for col in PSA_COLS[:5]:
        data[col] = [0.2, 0.15, 0.3, 0.08, 0.4, 0.25, 0.2, 0.12, 0.06]

    return pd.DataFrame(data)


def test_clean_nga_flatfile_screening(mock_raw_flatfile):
    periods = PSA_COLS[:5]
    df_clean = clean_nga_flatfile(mock_raw_flatfile, periods=periods, clip_rjb=0.01)

    # EQID 3 had Mw=3.5 (<4.0) -> must be dropped
    assert 3 not in df_clean['EQID'].values

    # Row with Rjb=-999 must be dropped
    assert not (df_clean['Rjb'] == -999).any()

    # Rjb=0.0 must be clipped to 0.01
    assert (df_clean['Rjb'] >= 0.01).all()

    # Log transforms must be natural log
    assert np.allclose(df_clean['log_Rjb'].values, np.log(df_clean['Rjb'].values))
    assert np.allclose(df_clean['log_Vs30'].values, np.log(df_clean['Vs30'].values))

    # Fault mechanism one-hot flags must exist and be binary
    for col in ['fault_SS', 'fault_NM', 'fault_RS']:
        assert col in df_clean.columns
        assert set(df_clean[col].unique()).issubset({0.0, 1.0})


def test_nga_mechanism_codes_follow_ngawest2_convention():
    """0=strike-slip, 1=normal, 2=reverse, 3=reverse-oblique, 4=normal-oblique."""
    from src.common.features import encode_nga_mechanism
    flags = encode_nga_mechanism(pd.Series([0, 1, 2, 3, 4]))
    assert flags['fault_SS'].tolist() == [1, 0, 0, 0, 0]
    assert flags['fault_NM'].tolist() == [0, 1, 0, 0, 1]
    assert flags['fault_RS'].tolist() == [0, 0, 1, 1, 0]
    # every record carries exactly one mechanism
    assert (flags.sum(axis=1) == 1).all()


def test_split_seismic_graphs():
    from unittest.mock import MagicMock
    # Create 10 mock graphs with distinct eq_id
    mock_graphs = []
    for eqid in range(10):
        g = MagicMock()
        g.eq_id = eqid
        mock_graphs.append(g)

    train, val, test = split_seismic_graphs(mock_graphs, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)

    assert len(train) == 7
    assert len(val) == 1
    assert len(test) == 2

    train_ids = {g.eq_id for g in train}
    val_ids = {g.eq_id for g in val}
    test_ids = {g.eq_id for g in test}

    # Strict isolation: no overlapping earthquake events across splits
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0
