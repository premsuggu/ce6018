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

from ..common.data import clean_india, clean_nga
from ..common.features import CLASS_MEAN_VS30, NUM_PERIODS, PSA_COLS

FEATURE_COLS = ['Rjb', 'log10_Rjb', 'Vs30', 'log10_Vs30', 'Mw', 'fault_SS', 'fault_RS', 'fault_NM']
TARGET_COLS = ['log10_PGA'] + [f'log10_{p}' for p in PSA_COLS]


def period_to_float(col: str) -> Optional[float]:
    """Extracts numeric period in seconds from period string (e.g. 'T0.010S' -> 0.01, 'sa_0.500' -> 0.5)."""
    m = re.search(r"(\d+\.?\d*)", str(col))
    return float(m.group(1)) if m else None


def _add_tabnet_columns(df: pd.DataFrame, periods: List[str]) -> pd.DataFrame:
    new = {'log10_Rjb': np.log10(df['Rjb']), 'log10_Vs30': np.log10(df['Vs30']),
           'log10_PGA': np.log10(df['PGA'])}
    for p in periods:
        new[f'log10_{p}'] = np.log10(df[p])
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def clean_nga_tabular(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """
    Shared NGA-West2 screening (src/common/data.clean_nga) plus log10 TabNet columns.
    Fault flags use the NGA convention 0=SS, {1,4}=NM, {2,3}=RS (src/common/features.py).
    """
    periods = [c for c in (periods or PSA_COLS) if c in df.columns]
    return _add_tabnet_columns(clean_nga(df, periods=periods, clip_rjb=clip_rjb), periods)


def clean_india_tabular(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """Shared India_ResP screening (src/common/data.clean_india) plus log10 TabNet columns."""
    periods = list(periods or PSA_COLS)
    return _add_tabnet_columns(clean_india(df, periods=periods, clip_rjb=clip_rjb), periods)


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
        scaler_X: Optional[StandardScaler] = None,
        scaler_y: Optional[StandardScaler] = None,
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

        # Fit StandardScalers on the training set only, unless external (e.g. source-model)
        # scalers are supplied for transfer learning.
        self.scaler_X = scaler_X if scaler_X is not None else StandardScaler().fit(X_train_raw)
        self.scaler_y = scaler_y if scaler_y is not None else StandardScaler().fit(y_train_raw)

        self.X_train = self.scaler_X.transform(X_train_raw).astype(np.float32)
        self.X_val = self.scaler_X.transform(X_val_raw).astype(np.float32)
        self.X_test = self.scaler_X.transform(X_test_raw).astype(np.float32)

        self.y_train = self.scaler_y.transform(y_train_raw).astype(np.float32)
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


def bundle_from_split(
    df_clean: pd.DataFrame,
    split: Dict[str, List[int]],
    periods: Optional[List[str]] = None,
    scaler_X: Optional[StandardScaler] = None,
    scaler_y: Optional[StandardScaler] = None,
) -> TabNetDataBundle:
    """Builds a bundle from a cleaned frame and an event split {'train','val','test': [EQIDs]}."""
    periods = list(periods or PSA_COLS)
    target_cols = ['log10_PGA'] + [f'log10_{p}' for p in periods]
    part = lambda name: df_clean[df_clean['EQID'].isin(split[name])].reset_index(drop=True)
    df_train, df_val, df_test = part('train'), part('val'), part('test')
    arr = lambda d, cols: d[cols].to_numpy(dtype=np.float32)
    return TabNetDataBundle(
        X_train_raw=arr(df_train, FEATURE_COLS), X_val_raw=arr(df_val, FEATURE_COLS), X_test_raw=arr(df_test, FEATURE_COLS),
        y_train_raw=arr(df_train, target_cols), y_val_raw=arr(df_val, target_cols), y_test_raw=arr(df_test, target_cols),
        feature_cols=FEATURE_COLS, target_cols=target_cols, periods=periods,
        df_train=df_train, df_val=df_val, df_test=df_test, df_clean=df_clean,
        scaler_X=scaler_X, scaler_y=scaler_y,
    )


def prepare_nga_tabnet_bundle(
    nga_path: Union[str, Path] = "dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx",
    periods: Optional[List[str]] = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
    split: Optional[Dict[str, List[int]]] = None,
) -> TabNetDataBundle:
    """
    Loads and screens NGA-West2 and returns a bundle. Pass `split` (the shared event split,
    results/splits/nga_split.json) for comparisons; otherwise a random event split is made.
    """
    periods = list(periods or PSA_COLS)
    df_clean = clean_nga_tabular(pd.read_excel(nga_path, engine="calamine"), periods=periods)
    if split is None:
        tr, va, te = split_tabular_events(df_clean, test_size=test_size, val_size=val_size, random_seed=random_seed)
        split = {'train': tr['EQID'].unique().tolist(), 'val': va['EQID'].unique().tolist(),
                 'test': te['EQID'].unique().tolist()}
    bundle = bundle_from_split(df_clean, split, periods)
    print(f"Bundle: train={len(bundle.df_train)} | val={len(bundle.df_val)} | test={len(bundle.df_test)} records")
    return bundle
