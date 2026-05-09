import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Data-related Constants
# -----------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_FRAC = 0.15
CLASS_MEAN_VS30 = {'A': 1500.0, 'B': 1067.7, 'C': 523.1, 'D': 254.6, 'E': 150.0}
VALID_CLASSES = list(CLASS_MEAN_VS30.keys())
NEHRP_TO_INT = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5}

NGA_FILENAME = 'dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx'
HIM_FILENAME = 'dataset/HimData-2.csv'

# -----------------------------
# Helper Functions
# -----------------------------

def period_to_float(col):
    """Converts a column name like 'T0.010S' to float 0.01."""
    return float(col[1:-1])

def clean_base_features(df, periods, is_nga=False):
    """Applies standard filtering and log-transformations to the ground motion data."""
    df = df.copy()
    base_cols = [
        'Earthquake Magnitude',
        'Joyner-Boore Dist. (km)',
        'Mechanism Based on Rake Angle',
        'Vs30_proxy',
        'NEHRP_Class_Encoded',
        'PGA (g)',
    ] + periods

    if is_nga:
        base_cols.append('PGV (cm/sec)')
    
    # Filter constraints: Ground motions must be positive
    filter_cols = ['Joyner-Boore Dist. (km)', 'Vs30_proxy', 'PGA (g)'] + periods
    if is_nga:
        filter_cols.append('PGV (cm/sec)')

    for col in filter_cols:
        df = df[df[col] > 0]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=base_cols).reset_index(drop=True)

    # Log transformations
    df['log10_Rjb'] = np.log10(df['Joyner-Boore Dist. (km)'])
    df['log10_Vs30_proxy'] = np.log10(df['Vs30_proxy'])
    df['log10_PGA'] = np.log10(df['PGA (g)'])
    if is_nga:
        df['log10_PGV'] = np.log10(df['PGV (cm/sec)'])
    for p in periods:
        df[f'log10_{p}'] = np.log10(df[p])

    log_cols = ['log10_Rjb', 'log10_Vs30_proxy', 'log10_PGA'] + [f'log10_{p}' for p in periods]
    if is_nga:
        log_cols.append('log10_PGV')
        
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=log_cols).reset_index(drop=True)
    return df

def load_nga_data():
    """Loads and preprocesses the NGA-West2 dataset."""
    if not os.path.exists(NGA_FILENAME):
        raise FileNotFoundError(f"NGA dataset file not found at {NGA_FILENAME}")

    print(f"Loading NGA data from {NGA_FILENAME}...")
    df_temp = pd.read_excel(NGA_FILENAME, engine='calamine', nrows=0)
    nga_period_cols = [c for c in df_temp.columns if c.startswith('T') and c.endswith('S') and period_to_float(c) <= 4.0]
    nga_period_cols = sorted(nga_period_cols, key=period_to_float)

    # Depth column selection
    nga_depth_col = None
    depth_candidates = [
        'Hypocenter Depth (km)', 'Depth to Top Of Fault Rupture Model',
        'Depth to Top of Shallowest Asperity (km)', 'Depth to Basement Rock',
        'Depth to Franciscan Rock (km)'
    ]
    for c in depth_candidates:
        if c in df_temp.columns:
            nga_depth_col = c
            break

    usecols = [
        'EQID', 'Station ID  No.',
        'Earthquake Magnitude', 'Joyner-Boore Dist. (km)',
        'Mechanism Based on Rake Angle', 'PGA (g)', 'PGV (cm/sec)',
        'Preferred NEHRP Based on Vs30', 'Vs30 (m/s) selected for analysis',
    ] + nga_period_cols
    if nga_depth_col:
        usecols.append(nga_depth_col)

    df = pd.read_excel(NGA_FILENAME, engine='calamine', usecols=usecols)
    
    if nga_depth_col:
        df['Depth (km)'] = pd.to_numeric(df[nga_depth_col], errors='coerce')
    else:
        df['Depth (km)'] = np.nan

    df['NEHRP_Class'] = df['Preferred NEHRP Based on Vs30'].astype(str).str.strip().str.upper().str[0]
    df['NEHRP_Class'] = df['NEHRP_Class'].where(df['NEHRP_Class'].isin(VALID_CLASSES), np.nan)
    df['NEHRP_Class_Encoded'] = df['NEHRP_Class'].map(NEHRP_TO_INT).astype('float32')
    df['Vs30_proxy'] = df['NEHRP_Class'].map(CLASS_MEAN_VS30).astype('float32')

    return clean_base_features(df, nga_period_cols, is_nga=True), nga_period_cols

def load_him_data():
    """Loads and preprocesses the Himalayan dataset, matching periods with NGA."""
    if not os.path.exists(HIM_FILENAME):
        raise FileNotFoundError(f"Himalayan dataset file not found at {HIM_FILENAME}")
    if not os.path.exists(NGA_FILENAME):
        raise FileNotFoundError(f"NGA dataset required for period matching not found at {NGA_FILENAME}")

    print(f"Loading Himalayan data from {HIM_FILENAME}...")
    df = pd.read_csv(HIM_FILENAME)
    df = df.rename(columns={
        'Magnitude': 'Earthquake Magnitude',
        'Joyner_Boore_Rjb': 'Joyner-Boore Dist. (km)',
        'Fault_Mechanisc': 'Mechanism Based on Rake Angle',
        'PGA': 'PGA (g)'
    })

    if 'depth' in df.columns:
        df['Depth (km)'] = pd.to_numeric(df['depth'], errors='coerce')

    df['NEHRP_Class'] = df['Soil_site_class'].astype(str).str.strip().str.upper()
    df['NEHRP_Class'] = df['NEHRP_Class'].where(df['NEHRP_Class'].isin(VALID_CLASSES), np.nan)
    df['NEHRP_Class_Encoded'] = df['NEHRP_Class'].map(NEHRP_TO_INT).astype('float32')
    df['Vs30_proxy'] = df['NEHRP_Class'].map(CLASS_MEAN_VS30).astype('float32')

    # Match periods with NGA
    df_temp_nga = pd.read_excel(NGA_FILENAME, engine='calamine', nrows=0)
    nga_period_cols = [c for c in df_temp_nga.columns if c.startswith('T') and c.endswith('S') and period_to_float(c) <= 4.0]
    nga_period_cols = sorted(nga_period_cols, key=period_to_float)
    
    him_period_cols = [c for c in df.columns if c.startswith('T') and c.endswith('S') and period_to_float(c) <= 4.0]
    common_periods = sorted(set(him_period_cols) & set(nga_period_cols), key=period_to_float)

    clean_df = clean_base_features(df, common_periods, is_nga=False)
    
    source_output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]
    transfer_output_cols = ['log10_PGA'] + [f'log10_{p}' for p in common_periods]
    target_indices_to_keep = [source_output_cols.index(t) for t in transfer_output_cols]

    return clean_df, common_periods, target_indices_to_keep, len(source_output_cols)

def get_train_val_test_split(X, y):
    """Splits data into training, validation, and test sets, returning both data and indices."""
    indices = np.arange(len(X))
    X_train_full, X_test, y_train_full, y_test, idx_train_full, idx_test = train_test_split(
        X, y, indices, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_train_full, y_train_full, idx_train_full, test_size=VAL_FRAC, random_state=RANDOM_SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, idx_train, idx_val, idx_test
