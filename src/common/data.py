"""
Shared data cleaning for NGA-West2 and India_ResP.

Both TabNet and the GNN start from the *same* standardized frame produced here, so
they train and are tested on identical records. Model-specific columns (log10 vs ln
features, graph structures) are derived afterwards inside each package.

Standardized columns produced by both cleaners:
    record_id, EQID, station_id, Mw, Rjb, Repi, Vs30, fault_SS, fault_RS, fault_NM,
    PGA, and every PSA period column ('T0.010S' ... 'T4.000S'), all in g.
"""

from typing import List, Optional

import numpy as np
import pandas as pd

from .features import PSA_COLS, encode_india_mechanism, encode_nga_mechanism, vs30_from_class

NGA_PATH = "dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx"
INDIA_PATH = "dataset/India_ResP.csv"

STANDARD_COLS = [
    'record_id', 'EQID', 'station_id', 'Mw', 'Rjb', 'Repi', 'Vs30',
    'fault_SS', 'fault_RS', 'fault_NM', 'PGA',
]

_NGA_MAP = {
    'Record Sequence Number': 'record_id',
    'EQID': 'EQID',
    'Station ID  No.': 'station_id',
    'Earthquake Magnitude': 'Mw',
    'Joyner-Boore Dist. (km)': 'Rjb',
    'EpiD (km)': 'Repi',
    'ClstD (km)': 'Rrup',
    'Vs30 (m/s) selected for analysis': 'Vs30',
    'PGA (g)': 'PGA',
}
_NGA_OPTIONAL = {'Station Latitude': 'Station_Lat', 'Station Longitude': 'Station_Lon',
                 'Hypocenter Latitude (deg)': 'Hypo_Lat', 'Hypocenter Longitude (deg)': 'Hypo_Lon'}
_NGA_MECH = 'Mechanism Based on Rake Angle'


def clean_nga(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
    mw_range=(4.0, 7.9),
    rjb_max: float = 1000.0,
) -> pd.DataFrame:
    """
    Screens the raw NGA-West2 flatfile.

    Rules (a record is dropped if any fails):
      * -999 sentinel / NaN in Mw, Rjb, Repi, Rrup, Vs30, PGA, mechanism or any PSA period
      * 4.0 <= Mw <= 7.9, 0 <= Rjb <= 1000 km
      * Rrup > 0, Repi > 0, Vs30 > 0, PGA > 0, every PSA > 0 (log transforms)
    Rjb is clipped at `clip_rjb` km so log(Rjb) is finite.
    """
    periods = list(PSA_COLS if periods is None else periods)
    required = list(_NGA_MAP) + [_NGA_MECH] + periods
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in NGA flatfile: {missing}")

    out = df[[c for c in required + list(_NGA_OPTIONAL) if c in df.columns]].copy()
    out = out.rename(columns={**_NGA_MAP, **_NGA_OPTIONAL})

    numeric = ['Mw', 'Rjb', 'Repi', 'Rrup', 'Vs30', 'PGA', _NGA_MECH] + periods
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    valid = out[numeric].notna().all(axis=1) & (out[numeric] != -999).all(axis=1)
    valid &= out['Mw'].between(*mw_range) & out['Rjb'].between(0.0, rjb_max)
    valid &= (out[['Rrup', 'Repi', 'Vs30', 'PGA'] + periods] > 0).all(axis=1)
    out = out[valid].copy()

    out['Rjb'] = out['Rjb'].clip(lower=clip_rjb)
    out = pd.concat([out, encode_nga_mechanism(out[_NGA_MECH])], axis=1)
    out['EQID'] = out['EQID'].astype(int)
    out['record_id'] = out['record_id'].astype(int)

    extra = [c for c in ['Rrup', 'Station_Lat', 'Station_Lon', 'Hypo_Lat', 'Hypo_Lon'] if c in out.columns]
    return out[STANDARD_COLS + extra + periods].reset_index(drop=True)


def clean_india(
    df: pd.DataFrame,
    periods: Optional[List[str]] = None,
    clip_rjb: float = 0.01,
) -> pd.DataFrame:
    """
    Screens dataset/India_ResP.csv and harmonizes it to the standard frame.

    * 'D_T0.01' style columns are renamed to 'T0.010S'.
    * Vs30 is a class proxy (CLASS_MEAN_VS30); records without a site class are
      dropped rather than assigned an arbitrary default.
    * Records with M < 3, Repi <= 0 or any non-positive PGA / PSA are dropped.
    """
    periods = list(PSA_COLS if periods is None else periods)
    out = df.copy()
    out = out.rename(columns={c: f"T{float(c[3:]):.3f}S" for c in out.columns if c.startswith('D_T')})
    missing = [c for c in ['EvID', 'Stcode', 'M', 'RJB', 'Repi', 'Vs30Sc', 'FM_Type', 'PGA'] + periods
               if c not in out.columns]
    if missing:
        raise KeyError(f"Missing required columns in India_ResP: {missing}")

    out['Vs30'] = vs30_from_class(out['Vs30Sc'])
    for col in ['M', 'RJB', 'Repi', 'PGA'] + periods:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    valid = out[['M', 'RJB', 'Repi', 'PGA', 'Vs30'] + periods].notna().all(axis=1)
    valid &= (out['M'] >= 3.0) & (out['RJB'] >= 0.0) & (out['Repi'] > 0.0)
    valid &= (out[['PGA'] + periods] > 0).all(axis=1)
    out = out[valid].copy()

    std = pd.DataFrame({
        'record_id': (out['slNo'] if 'slNo' in out.columns else pd.Series(np.arange(len(out)), index=out.index)).astype(int),
        'EQID': out['EvID'].astype(int),
        'station_id': out['Stcode'].astype(str),
        'Mw': out['M'].astype(float),
        'Rjb': out['RJB'].astype(float).clip(lower=clip_rjb),
        'Repi': out['Repi'].astype(float),
        'Vs30': out['Vs30'].astype(float),
    }, index=out.index)
    std = pd.concat([std, encode_india_mechanism(out['FM_Type'])], axis=1)
    std['PGA'] = out['PGA'].astype(float)
    std['Vs30Sc'] = out['Vs30Sc'].astype(str)
    std['FM_Type'] = out['FM_Type'].astype(str)
    std = pd.concat([std, out[periods].astype(float)], axis=1)
    return std.reset_index(drop=True)


def load_nga(path: str = NGA_PATH, periods: Optional[List[str]] = None) -> pd.DataFrame:
    """Reads the NGA flatfile with the fast calamine engine and cleans it."""
    return clean_nga(pd.read_excel(path, engine='calamine'), periods=periods)


def load_india(path: str = INDIA_PATH, periods: Optional[List[str]] = None) -> pd.DataFrame:
    return clean_india(pd.read_csv(path), periods=periods)


def target_matrix_ln(df: pd.DataFrame, periods: Optional[List[str]] = None) -> np.ndarray:
    """[N, 1 + P] natural-log targets ordered as [PGA, PSA(T1) ... PSA(TP)]."""
    periods = list(PSA_COLS if periods is None else periods)
    return np.log(df[['PGA'] + periods].to_numpy(dtype=float))
