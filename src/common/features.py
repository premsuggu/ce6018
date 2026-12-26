"""
Shared feature definitions used by every model in the repository (TabNet and GNN).

Keeping these in one module guarantees that both model families see *identical*
inputs, targets, fault-mechanism flags and site proxies, which is a prerequisite
for a fair comparison.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Target periods
# ---------------------------------------------------------------------------
# 90 pseudo-spectral acceleration periods: the exact intersection of the
# NGA-West2 flatfile and dataset/India_ResP.csv (0.01 s to 4.0 s).
PSA_COLS: List[str] = [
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
NUM_PERIODS: int = len(PSA_COLS)


def period_seconds(period_cols: List[str]) -> np.ndarray:
    """'T0.010S' -> 0.01 (vectorised over a list of period column names)."""
    return np.array([float(str(c).strip('TtSs')) for c in period_cols], dtype=float)


# ---------------------------------------------------------------------------
# Fault mechanism encoding
# ---------------------------------------------------------------------------
# Order of the one-hot flags inside every 8-D feature vector.
FAULT_COLS: List[str] = ['fault_SS', 'fault_RS', 'fault_NM']


def encode_nga_mechanism(codes: pd.Series) -> pd.DataFrame:
    """
    Decodes NGA-West2 'Mechanism Based on Rake Angle' into one-hot flags.

    NGA-West2 convention (verified against the flatfile's rake angles):
        0 = strike-slip, 1 = normal, 2 = reverse,
        3 = reverse-oblique, 4 = normal-oblique.
    Oblique classes are merged into their dip-slip parent (the convention used by
    the NGA-West2 GMMs): {0} -> SS, {1, 4} -> NM, {2, 3} -> RS.
    """
    c = pd.to_numeric(codes, errors='coerce')
    return pd.DataFrame({
        'fault_SS': (c == 0).astype(float),
        'fault_RS': c.isin([2, 3]).astype(float),
        'fault_NM': c.isin([1, 4]).astype(float),
    }, index=codes.index)


def encode_india_mechanism(fm_type: pd.Series) -> pd.DataFrame:
    """
    Decodes India_ResP 'FM_Type' strings into the same flags.
        'Thrust' -> RS, 'Strike-slip' -> SS, 'Normal ...' -> NM,
        'Oblique-Thrust (Reverse+SS)' -> RS = SS = 0.5.
    """
    s = fm_type.astype(str).str.strip().str.lower()
    oblique = s.str.contains('oblique')
    return pd.DataFrame({
        'fault_SS': np.where(oblique, 0.5, s.str.contains('strike').astype(float)),
        'fault_RS': np.where(oblique, 0.5, s.str.contains('thrust').astype(float)),
        'fault_NM': s.str.contains('normal').astype(float),
    }, index=fm_type.index).astype(float)


# ---------------------------------------------------------------------------
# Site proxy
# ---------------------------------------------------------------------------
# Representative Vs30 (m/s) for NEHRP site classes (India_ResP only reports class).
CLASS_MEAN_VS30: Dict[str, float] = {
    'A': 1500.0,
    'B': 1067.7,
    'C': 523.1,
    'D': 254.6,
    'E': 150.0,
}


def vs30_from_class(site_class: pd.Series) -> pd.Series:
    """Maps a NEHRP class letter to its representative Vs30; unknown -> NaN."""
    letter = site_class.astype(str).str.strip().str.upper().str[0]
    return letter.map(CLASS_MEAN_VS30).astype(float)


# ---------------------------------------------------------------------------
# Model input vector
# ---------------------------------------------------------------------------
def build_feature_matrix(
    rjb: np.ndarray,
    vs30: np.ndarray,
    mw: np.ndarray,
    fault: np.ndarray,
    log_fn=np.log,
) -> np.ndarray:
    """
    Builds the 8-D input [Rjb, log(Rjb), Vs30, log(Vs30), Mw, SS, RS, NM].
    TabNet uses log_fn=np.log10, the GNN uses np.log.
    `fault` has shape [N, 3] ordered as FAULT_COLS.
    """
    rjb = np.asarray(rjb, dtype=float)
    vs30 = np.asarray(vs30, dtype=float)
    mw = np.asarray(mw, dtype=float)
    fault = np.asarray(fault, dtype=float).reshape(-1, 3)
    return np.column_stack([rjb, log_fn(rjb), vs30, log_fn(vs30), mw, fault]).astype(np.float32)
