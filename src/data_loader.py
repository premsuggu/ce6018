import os
import re
import numpy as np
import pandas as pd
import scipy.io
from sklearn.model_selection import train_test_split

# -----------------------------
# Data-related Constants
# -----------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_FRAC = 0.15
CLASS_MEAN_VS30 = {'A': 1500.0, 'B': 1067.7, 'C': 523.1, 'D': 254.6, 'E': 150.0}

# -----------------------------
# Dataset Registry
# -----------------------------

DATASET_REGISTRY = {
    'nga': {
        'path': 'dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx',
        'format': 'excel',
        'loader_kwargs': {'engine': 'calamine'},
        'feature_map': {
            'Earthquake Magnitude': 'mag',
            'Joyner-Boore Dist. (km)': 'dist',
            'Vs30 (m/s) selected for analysis': 'vs30',
            'Mechanism Based on Rake Angle': 'mech',
            'Hypocenter Depth (km)': 'depth'
        },
        'target_map': {'PGA (g)': 'pga', 'PGV (cm/sec)': 'pgv'},
        'sa_pattern': r'^T([\d.]+)S$'
    },
    'him': {
        'path': 'dataset/HimData-2.csv',
        'format': 'csv',
        'feature_map': {
            'Magnitude': 'mag',
            'Joyner_Boore_Rjb': 'dist',
            'Fault_Mechanisc': 'mech',
            'depth': 'depth'
        },
        'soil_class_col': 'Soil_site_class',
        'target_map': {'PGA': 'pga'},
        'sa_pattern': r'^T([\d.]+)S$'
    },
    'esm': {
        'path': 'dataset/ESM_Inputs_8543 (1).mat',
        'format': 'mat',
        'feature_map': {
            'IP1_Event_Magnitude_new': 'mag',
            'IP2_R_epi_new': 'dist',
            'IP3_Vs30_new': 'vs30',
            'IP5_Fault_new': 'mech',
            'IP4_Event_Depth_new': 'depth'
        },
        'target_matrix': 'U_geomean_Hor_new',
        'period_vector': 'period'
    }
}

# -----------------------------
# Unified Loader Class
# -----------------------------

class UnifiedDataLoader:
    def __init__(self, dataset_name, test_size=TEST_SIZE, val_frac=VAL_FRAC, random_seed=RANDOM_SEED):
        if dataset_name not in DATASET_REGISTRY:
            raise ValueError(f"Dataset '{dataset_name}' not found.")
        self.config = DATASET_REGISTRY[dataset_name]
        self.dataset_name = dataset_name
        self.test_size = test_size
        self.val_frac = val_frac
        self.random_seed = random_seed
        self.df = None

    def _load_raw(self):
        path = self.config['path']
        fmt = self.config['format']
        if not os.path.exists(path): raise FileNotFoundError(f"Missing {path}")

        if fmt == 'excel': return pd.read_excel(path, **self.config.get('loader_kwargs', {}))
        if fmt == 'csv': return pd.read_csv(path)
        if fmt == 'mat':
            mat = scipy.io.loadmat(path)
            data = {u: mat[r].flatten() for r, u in self.config['feature_map'].items()}
            periods = mat[self.config['period_vector']].flatten()
            sa_mat = mat[self.config['target_matrix']]
            for i, p in enumerate(periods): data[f'sa_{p:.3f}'] = sa_mat[:, i]
            # Map PGA as sa_0.010 if pga missing
            if 'pga' not in data: data['pga'] = sa_mat[:, np.argmin(np.abs(periods - 0.01))]
            return pd.DataFrame(data)

    def load_and_standardize(self):
        print(f"Loading {self.dataset_name}...")
        df = self._load_raw()
        
        # 1. Standard Rename
        if self.config['format'] != 'mat':
            rename_map = {**self.config.get('feature_map', {}), **self.config.get('target_map', {})}
            df = df.rename(columns=rename_map)
            # Handle SA pattern
            pat = self.config.get('sa_pattern')
            if pat:
                for col in df.columns:
                    m = re.match(pat, col)
                    if m: df = df.rename(columns={col: f'sa_{float(m.group(1)):.3f}'})

        # 2. Dataset-specific derived logic
        if self.dataset_name == 'him' and 'soil_class_col' in self.config:
            # Map soil class to vs30 proxy
            df['vs30'] = df[self.config['soil_class_col']].astype(str).str.strip().str.upper().str[0].map(CLASS_MEAN_VS30)

        # 3. Numeric Conversion & Cleaning
        cols_to_check = [c for c in df.columns if any(c.startswith(pre) for p in ['mag','dist','vs30','mech','depth','pga','pgv','sa_'] for pre in [p])]
        for col in cols_to_check: df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Core features for cleaning
        core = [c for c in ['mag', 'dist', 'pga'] if c in df.columns]
        df = df.dropna(subset=core).reset_index(drop=True)
        df = df[(df['dist'] > 0) & (df['pga'] > 0)]

        # 4. Identify I/O Columns
        self.input_cols = [c for c in ['mag', 'dist', 'vs30', 'mech', 'depth'] if c in df.columns]
        
        # Filter SA columns to only include periods <= 4.0s
        all_sa_cols = [c for c in df.columns if c.startswith('sa_')]
        sa_cols = sorted([c for c in all_sa_cols if float(c.split('_')[1]) <= 4.0], 
                        key=lambda x: float(x.split('_')[1]))
        
        self.output_cols = [c for c in ['pga', 'pgv'] if c in df.columns] + sa_cols
        self.periods = [float(c.split('_')[1]) for c in sa_cols]

        # 5. Log Transforms
        log_targets = ['dist', 'vs30', 'pga', 'pgv'] + sa_cols
        for col in log_targets:
            if col in df.columns: df[f'log10_{col}'] = np.log10(df[col])
        
        # Fixed 6-feature input set: Magnitude, Rjb, Log(Rjb), Log(Vs30), vs30, Fault type
        self.train_in = ['mag', 'dist', 'log10_dist', 'log10_vs30', 'vs30', 'mech']
        # Ensure all required training columns exist
        for col in self.train_in:
            if col not in df.columns:
                df[col] = 0.0 # Safety fallback
        
        self.train_out = [f'log10_{c}' for c in self.output_cols]
        
        self.df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=self.train_in + self.train_out).reset_index(drop=True)
        print(f"Loaded {self.dataset_name}: {len(self.df)} records, {len(self.train_in)} inputs, {len(self.train_out)} outputs.")
        return self.df

    def get_splits(self):
        if self.df is None: self.load_and_standardize()
        X, y = self.df[self.train_in].values, self.df[self.train_out].values
        idx = np.arange(len(X))
        X_tr_f, X_te, y_tr_f, y_te, idx_tr_f, idx_te = train_test_split(X, y, idx, test_size=self.test_size, random_state=self.random_seed)
        X_tr, X_val, y_tr, y_val, idx_tr, idx_val = train_test_split(X_tr_f, y_tr_f, idx_tr_f, test_size=self.val_frac, random_state=self.random_seed)
        
        return {
            'X_train': X_tr, 'X_val': X_val, 'X_test': X_te,
            'y_train': y_tr, 'y_val': y_val, 'y_test': y_te,
            'idx_train': idx_tr, 'idx_val': idx_val, 'idx_test': idx_te,
            'input_dim': len(self.train_in), 'output_dim': len(self.train_out),
            'input_cols': self.train_in, 'output_cols': self.train_out, 'periods': self.periods
        }

def load_dataset(name):
    return UnifiedDataLoader(name).get_splits()
