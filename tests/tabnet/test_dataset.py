"""
Unit tests for TabNet dataset preparation, physical screening, and event splitting.
"""

import numpy as np
import pandas as pd
import pytest

from src.tabnet.dataset import (
    FEATURE_COLS,
    PSA_COLS,
    TARGET_COLS,
    TabNetDataBundle,
    clean_nga_tabular,
    period_to_float,
    split_tabular_events,
)


@pytest.fixture
def mock_nga_df():
    """Generates synthetic tabular NGA data across 4 unique earthquake events."""
    rows = []
    periods_subset = PSA_COLS[:10]

    for eqid in [101, 102, 103, 104]:
        mw = 5.0 + (eqid - 100) * 0.6
        mech = 0 if eqid % 2 == 0 else 2  # 0=SS, 2=RS (Thrust)
        for st in range(5):
            rjb = 5.0 + st * 20.0
            row = {
                'EQID': eqid,
                'Earthquake Magnitude': mw,
                'Joyner-Boore Dist. (km)': rjb,
                'ClstD (km)': rjb + 2.0,
                'Vs30 (m/s) selected for analysis': 760.0 - st * 80.0,
                'Mechanism Based on Rake Angle': mech,
                'Record Sequence Number': eqid * 10 + st,
                'Station ID  No.': st,
                'EpiD (km)': rjb + 3.0,
                'PGA (g)': 0.1 / (1.0 + rjb * 0.05),
            }
            for p in periods_subset:
                row[p] = row['PGA (g)'] * 1.5
            rows.append(row)

    # Add a row with -999 sentinel to test filtering
    bad_row = rows[0].copy()
    bad_row['PGA (g)'] = -999.0
    bad_row['EQID'] = 999
    rows.append(bad_row)

    return pd.DataFrame(rows), periods_subset


def test_period_to_float():
    assert period_to_float('T0.010S') == 0.010
    assert period_to_float('T1.500S') == 1.500
    assert period_to_float('sa_0.200') == 0.200
    assert period_to_float('invalid') is None


def test_clean_nga_tabular(mock_nga_df):
    df_raw, periods_subset = mock_nga_df
    df_clean = clean_nga_tabular(df_raw, periods=periods_subset)

    # 20 valid rows (bad_row excluded)
    assert len(df_clean) == 20
    assert 999 not in df_clean['EQID'].values

    # Check transformed columns
    for col in FEATURE_COLS:
        assert col in df_clean.columns

    assert 'log10_PGA' in df_clean.columns
    for p in periods_subset:
        assert f'log10_{p}' in df_clean.columns

    # Verify one-hot fault mechanisms
    assert set(df_clean['fault_SS'].unique()).issubset({0.0, 1.0})
    assert set(df_clean['fault_RS'].unique()).issubset({0.0, 1.0})
    assert (df_clean['fault_NM'] == 0.0).all()  # mock only had SS and RS


def test_split_tabular_events(mock_nga_df):
    df_raw, periods_subset = mock_nga_df
    df_clean = clean_nga_tabular(df_raw, periods=periods_subset)

    df_train, df_val, df_test = split_tabular_events(df_clean, test_size=0.25, val_size=0.25, random_seed=42)

    events_train = set(df_train['EQID'].unique())
    events_val = set(df_val['EQID'].unique())
    events_test = set(df_test['EQID'].unique())

    # Assert ZERO event leakage between splits
    assert len(events_train & events_val) == 0
    assert len(events_train & events_test) == 0
    assert len(events_val & events_test) == 0
    assert len(events_train | events_val | events_test) == 4


def test_tabnet_data_bundle(mock_nga_df):
    df_raw, periods_subset = mock_nga_df
    df_clean = clean_nga_tabular(df_raw, periods=periods_subset)
    df_train, df_val, df_test = split_tabular_events(df_clean, test_size=0.25, val_size=0.25, random_seed=42)

    target_cols = ['log10_PGA'] + [f'log10_{p}' for p in periods_subset]

    bundle = TabNetDataBundle(
        X_train_raw=df_train[FEATURE_COLS].to_numpy(dtype=np.float32),
        X_val_raw=df_val[FEATURE_COLS].to_numpy(dtype=np.float32),
        X_test_raw=df_test[FEATURE_COLS].to_numpy(dtype=np.float32),
        y_train_raw=df_train[target_cols].to_numpy(dtype=np.float32),
        y_val_raw=df_val[target_cols].to_numpy(dtype=np.float32),
        y_test_raw=df_test[target_cols].to_numpy(dtype=np.float32),
        feature_cols=FEATURE_COLS,
        target_cols=target_cols,
        periods=periods_subset,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
    )

    assert bundle.input_dim == 8
    assert bundle.output_dim == 1 + len(periods_subset)
    assert bundle.X_train.shape[1] == 8
    assert bundle.y_train.shape[1] == bundle.output_dim

    # Scaler mean on training set should be approximately 0.0
    assert np.allclose(np.mean(bundle.X_train, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.mean(bundle.y_train, axis=0), 0.0, atol=1e-5)
