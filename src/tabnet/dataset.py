"""
TabNet dataset preparation, physical screening, and event-based splitting.
Harmonized with NGA-West2 and Himalayan regional catalogs (90 PSA periods + 1 PGA).
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

FEATURE_COLS = ['Rjb', 'log10_Rjb', 'Vs30', 'log10_Vs30', 'Mw', 'fault_SS', 'fault_RS', 'fault_NM']
TARGET_COLS = ['log10_PGA'] + [f'log10_{p}' for p in PSA_COLS]

CLASS_MEAN_VS30 = {'A': 1500.0, 'B': 1067.7, 'C': 523.1, 'D': 254.6, 'E': 150.0}


def period_to_float(col: str) -> Optional[float]:
    """Extracts numeric period in seconds from period string (e.g. 'T0.010S' -> 0.01, 'sa_0.500' -> 0.5)."""
    m = re.search(r"(\d+\.?\d*)", str(col))
    return float(m.group(1)) if m else None


def clean_nga_tabular(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """
    Cleans raw NGA-West2 flatfile data for TabNet modeling.

    Screening criteria:
    - Drops sentinel value -999 and NaNs for core source/site features and target accelerations.
    - Physical boundaries: 4.0 <= Mw <= 7.9, 0 <= Rjb <= 1000 km.
    - Strict positivity: ClstD > 0, PGA > 0, Vs30 > 0, PSA periods > 0.
    - Clips Rjb at >= clip_rjb km to prevent log10(0) singularity.
    - One-hot encodes fault mechanisms: Strike-Slip (SS), Normal (NM), Reverse (RS).
    - Computes log10 transforms for features and target accelerations.
    """
    if periods is None:
        periods = [c for c in PSA_COLS if c in df.columns]

    eqid_col = 'EQID'
    mw_col = 'Earthquake Magnitude'
    rjb_col = 'Joyner-Boore Dist. (km)'
    rrup_col = 'ClstD (km)'
    vs30_col = 'Vs30 (m/s) selected for analysis'
    pga_col = 'PGA (g)'
    fault_col = 'Mechanism Based on Rake Angle'

    required = [eqid_col, mw_col, rjb_col, rrup_col, vs30_col, pga_col, fault_col] + periods
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in NGA flatfile: {missing}")

    df_clean = df.copy()

    # Rule 1: Convert numeric core columns, strip -999/NaN
    for col in [mw_col, rjb_col, rrup_col, vs30_col, pga_col]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean = df_clean[(df_clean[col] != -999) & (df_clean[col].notna())]

    # Rule 2: Convert PSA columns to numeric; drop rows where ANY PSA period is -999/NaN/zero
    for col in periods:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean = df_clean[(df_clean[col] != -999) & (df_clean[col].notna()) & (df_clean[col] > 0)]

    # Rule 3: Physical range constraints
    df_clean = df_clean[(df_clean[mw_col] >= 4.0) & (df_clean[mw_col] <= 7.9)]
    df_clean = df_clean[(df_clean[rjb_col] >= 0.0) & (df_clean[rjb_col] <= 1000.0)]
    df_clean = df_clean[(df_clean[rrup_col] > 0.0) & (df_clean[pga_col] > 0.0) & (df_clean[vs30_col] > 0.0)]

    # Rule 4: Fault mechanism filter (-999 removed)
    df_clean = df_clean[(df_clean[fault_col] != -999) & (df_clean[fault_col] != '-999')]
    mech_numeric = pd.to_numeric(df_clean[fault_col], errors='coerce')
    df_clean = df_clean[mech_numeric.notna()]
    mech_numeric = mech_numeric.loc[df_clean.index].astype(int)

    # Standardize and add new columns together in a single dict to prevent fragmentation
    rjb_clipped = np.clip(df_clean[rjb_col].astype(float), clip_rjb, None)
    new_cols = {
        'EQID': df_clean[eqid_col].astype(int),
        'Mw': df_clean[mw_col].astype(float),
        'Rjb': rjb_clipped,
        'Vs30': df_clean[vs30_col].astype(float),
        'PGA': df_clean[pga_col].astype(float),
        'log10_Rjb': np.log10(rjb_clipped),
        'log10_Vs30': np.log10(df_clean[vs30_col].astype(float)),
        'log10_PGA': np.log10(df_clean[pga_col].astype(float)),
        'fault_SS': (mech_numeric == 0).astype(float),
        'fault_NM': ((mech_numeric == 1) | (mech_numeric == 4)).astype(float),
        'fault_RS': ((mech_numeric == 2) | (mech_numeric == 3)).astype(float),
    }
    for p in periods:
        new_cols[f'log10_{p}'] = np.log10(df_clean[p].astype(float))

    df_clean = pd.concat([df_clean, pd.DataFrame(new_cols, index=df_clean.index)], axis=1)
    df_clean = df_clean.loc[:, ~df_clean.columns.duplicated()].reset_index(drop=True)
    return df_clean


def split_tabular_events(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits tabular earthquake records strictly by earthquake event ID (EQID)
    to prevent intra-event spatial data leakage between train, validation, and test sets.
    """
    unique_events = df['EQID'].unique()
    train_val_events, test_events = train_test_split(
        unique_events, test_size=test_size, random_state=random_seed
    )
    val_ratio_adjusted = val_size / (1.0 - test_size)
    train_events, val_events = train_test_split(
        train_val_events, test_size=val_ratio_adjusted, random_state=random_seed
    )

    df_train = df[df['EQID'].isin(train_events)].reset_index(drop=True)
    df_val = df[df['EQID'].isin(val_events)].reset_index(drop=True)
    df_test = df[df['EQID'].isin(test_events)].reset_index(drop=True)

    return df_train, df_val, df_test


class TabNetDataBundle:
    """Container holding feature arrays, targets, scalers, and column schemas for TabNet."""

    def __init__(
        self,
        X_train_raw: np.ndarray,
        X_val_raw: np.ndarray,
        X_test_raw: np.ndarray,
        y_train_raw: np.ndarray,
        y_val_raw: np.ndarray,
        y_test_raw: np.ndarray,
        feature_cols: List[str],
        target_cols: List[str],
        periods: List[str],
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        df_test: pd.DataFrame,
        df_clean: Optional[pd.DataFrame] = None,
    ):
        self.feature_cols = feature_cols
        self.target_cols = target_cols
        self.periods = periods

        self.df_train = df_train
        self.df_val = df_val
        self.df_test = df_test
        self.df_clean = df_clean if df_clean is not None else pd.concat([df_train, df_val, df_test], ignore_index=True)

        self.X_train_raw = X_train_raw
        self.X_val_raw = X_val_raw
        self.X_test_raw = X_test_raw

        self.y_train_raw = y_train_raw
        self.y_val_raw = y_val_raw
        self.y_test_raw = y_test_raw

        # Fit StandardScalers on training set only
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

        self.X_train = self.scaler_X.fit_transform(X_train_raw).astype(np.float32)
        self.X_val = self.scaler_X.transform(X_val_raw).astype(np.float32)
        self.X_test = self.scaler_X.transform(X_test_raw).astype(np.float32)

        self.y_train = self.scaler_y.fit_transform(y_train_raw).astype(np.float32)
        self.y_val = self.scaler_y.transform(y_val_raw).astype(np.float32)
        self.y_test = self.scaler_y.transform(y_test_raw).astype(np.float32)

    @property
    def input_dim(self) -> int:
        return len(self.feature_cols)

    @property
    def output_dim(self) -> int:
        return len(self.target_cols)

    def get_scaler_stats(self) -> Dict[str, np.ndarray]:
        """Returns mean and scale arrays for serialization."""
        return {
            'x_mean': self.scaler_X.mean_.astype(np.float32),
            'x_std': self.scaler_X.scale_.astype(np.float32),
            'y_mean': self.scaler_y.mean_.astype(np.float32),
            'y_std': self.scaler_y.scale_.astype(np.float32),
        }


def prepare_nga_tabnet_bundle(
    nga_path: Union[str, Path] = "dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx",
    periods: Optional[List[str]] = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
) -> TabNetDataBundle:
    """Loads NGA-West2 flatfile, screens data, performs event splitting, and returns a TabNetDataBundle."""
    if periods is None:
        periods = PSA_COLS

    print(f"Loading NGA-West2 flatfile with calamine engine: {nga_path}")
    df_raw = pd.read_excel(nga_path, engine="calamine")
    df_clean = clean_nga_tabular(df_raw, periods=periods)
    print(f"Cleaned dataset: {len(df_clean)} records across {df_clean['EQID'].nunique()} unique earthquake events.")

    df_train, df_val, df_test = split_tabular_events(
        df_clean, test_size=test_size, val_size=val_size, random_seed=random_seed
    )

    feature_cols = FEATURE_COLS
    target_cols = ['log10_PGA'] + [f'log10_{p}' for p in periods]

    X_train_raw = df_train[feature_cols].to_numpy(dtype=np.float32)
    X_val_raw = df_val[feature_cols].to_numpy(dtype=np.float32)
    X_test_raw = df_test[feature_cols].to_numpy(dtype=np.float32)

    y_train_raw = df_train[target_cols].to_numpy(dtype=np.float32)
    y_val_raw = df_val[target_cols].to_numpy(dtype=np.float32)
    y_test_raw = df_test[target_cols].to_numpy(dtype=np.float32)

    bundle = TabNetDataBundle(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        y_train_raw=y_train_raw,
        y_val_raw=y_val_raw,
        y_test_raw=y_test_raw,
        feature_cols=feature_cols,
        target_cols=target_cols,
        periods=periods,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        df_clean=df_clean,
    )

    print(f"Bundle prepared: Train={len(df_train)} | Val={len(df_val)} | Test={len(df_test)}")
    print(f"Features ({bundle.input_dim}D): {feature_cols}")
    print(f"Targets ({bundle.output_dim}D): PGA + {len(periods)} PSA periods")
    return bundle
