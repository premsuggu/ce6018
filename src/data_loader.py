import os
import re
from pathlib import Path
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

REPO_ROOT = Path(__file__).resolve().parent.parent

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
    },
    'india': {
        'path': 'dataset/India_ResP.csv',
        'format': 'csv',
        'feature_map': {
            'M': 'mag',
            'RJB': 'dist',
            'Evdepth_km_': 'depth'
        },
        'soil_class_col': 'Vs30Sc',
        'mech_raw_col': 'FM_Type',
        'mech_map': {
            'Strike-slip': 3.0,
            'Normal (down-dip extension)': 1.0,
            'Thrust': 2.0,
            'Oblique-Thrust (Reverse+SS)': 2.5
        },
        'target_map': {'PGA': 'pga', 'PGV': 'pgv'},
        'sa_pattern': r'^D_T([\d.]+)$'
    }
}

# -----------------------------
# Unified Loader Class
# -----------------------------

class UnifiedDataLoader:
    def __init__(self, dataset_name, test_size=TEST_SIZE, val_frac=VAL_FRAC, random_seed=RANDOM_SEED, is_tabnet=False, input_dim=None, output_dim=None):
        if dataset_name not in DATASET_REGISTRY:
            raise ValueError(f"Dataset '{dataset_name}' not found.")
        self.config = DATASET_REGISTRY[dataset_name]
        self.dataset_name = dataset_name
        self.test_size = test_size
        self.val_frac = val_frac
        self.random_seed = random_seed
        self.is_tabnet = is_tabnet
        self.input_dim = input_dim
        self.output_dim_hint = output_dim
        self.df = None

    def _resolve_path(self, raw_path):
        p = Path(raw_path)
        if p.exists():
            return str(p)
        rooted = REPO_ROOT / p
        if rooted.exists():
            return str(rooted)
        return str(raw_path)

    def _load_raw(self):
        path = self._resolve_path(self.config['path'])
        fmt = self.config['format']
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}")

        if fmt == 'excel':
            return pd.read_excel(path, **self.config.get('loader_kwargs', {}))
        if fmt == 'csv':
            return pd.read_csv(path)
        if fmt == 'mat':
            mat = scipy.io.loadmat(path)
            data = {u: mat[r].flatten() for r, u in self.config['feature_map'].items()}
            periods = mat[self.config['period_vector']].flatten()
            sa_mat = mat[self.config['target_matrix']]
            for i, p in enumerate(periods):
                data[f'sa_{p:.3f}'] = sa_mat[:, i]
            # Map PGA as sa_0.010 if pga missing
            if 'pga' not in data:
                data['pga'] = sa_mat[:, np.argmin(np.abs(periods - 0.01))]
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
                for col in list(df.columns):
                    m = re.match(pat, col)
                    if m:
                        df = df.rename(columns={col: f'sa_{float(m.group(1)):.3f}'})

        # 2. Dataset-specific derived logic
        # Handle Soil Class -> Vs30 Proxy
        if 'soil_class_col' in self.config and self.config['soil_class_col'] in df.columns:
            df['vs30'] = df[self.config['soil_class_col']].astype(str).str.strip().str.upper().str[0].map(CLASS_MEAN_VS30)
            
        # Handle Mechanism Mapping
        if 'mech_map' in self.config and self.config.get('mech_raw_col') in df.columns:
            df['mech'] = df[self.config['mech_raw_col']].map(self.config['mech_map'])

        # 3. Numeric Conversion & Cleaning
        cols_to_check = [c for c in df.columns if any(c.startswith(pre) for p in ['mag','dist','vs30','mech','depth','pga','pgv','sa_'] for pre in [p])]
        for col in cols_to_check:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Core features for cleaning
        core = [c for c in ['mag', 'dist', 'pga'] if c in df.columns]
        df = df.dropna(subset=core).reset_index(drop=True)
        df = df[(df['dist'] > 0) & (df['pga'] > 0)]

        # 4. Identify I/O Columns
        self.input_cols = [c for c in ['mag', 'dist', 'vs30', 'mech', 'depth'] if c in df.columns]
        
        # Identify SA columns matching output_dim_hint or default
        all_sa_cols = [c for c in df.columns if c.startswith('sa_')]
        if self.output_dim_hint is not None and self.output_dim_hint <= 92:
            sa_cols = sorted([c for c in all_sa_cols if float(c.split('_')[1]) <= 4.0], 
                            key=lambda x: float(x.split('_')[1]))
        else:
            sa_cols = sorted(all_sa_cols, key=lambda x: float(x.split('_')[1]))
        
        self.output_cols = [c for c in ['pga', 'pgv'] if c in df.columns] + sa_cols
        self.periods = [float(c.split('_')[1]) for c in sa_cols]

        # 5. Log Transforms
        log_targets = ['dist', 'vs30', 'pga', 'pgv'] + sa_cols
        for col in log_targets:
            if col in df.columns:
                df[f'log10_{col}'] = np.log10(df[col])
        
        # Select input feature schema based on expected input_dim or is_tabnet
        if self.input_dim == 5:
            # 5-feature canonical source schema: Magnitude, Log(Rjb), Log(Vs30), Fault mech, Depth
            self.train_in = ['mag', 'log10_dist', 'log10_vs30', 'mech', 'depth']
        elif self.input_dim == 6:
            # 6-feature physics schema: Magnitude, Rjb, Log(Rjb), Log(Vs30), Vs30, Fault mech
            self.train_in = ['mag', 'dist', 'log10_dist', 'log10_vs30', 'vs30', 'mech']
        elif getattr(self, 'is_tabnet', False) or self.input_dim == 12:
            # 12-feature one-hot encoded TabNet schema
            df['log10_Rjb'] = np.log10(df['dist'])
            df['log10_Vs30'] = np.log10(df['vs30'])
            for m in [0, 1, 2, 3]:
                df[f'Mech_{m}'] = (df['mech'] == m).astype('float32')
            
            def get_s(v):
                best_diff = 99999
                best_cls = 3
                for k, cv in CLASS_MEAN_VS30.items():
                    if abs(v - cv) < best_diff:
                        best_diff = abs(v - cv)
                        best_cls = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5}[k]
                return best_cls
            site_ints = df['vs30'].apply(get_s)
            for c in [1, 2, 3, 4, 5]:
                df[f'Site_{c}'] = (site_ints == c).astype('float32')
            
            self.train_in = ['mag', 'log10_Rjb', 'log10_Vs30', 'Mech_0', 'Mech_1', 'Mech_2', 'Mech_3', 'Site_1', 'Site_2', 'Site_3', 'Site_4', 'Site_5']
        else:
            self.train_in = ['mag', 'dist', 'log10_dist', 'log10_vs30', 'vs30', 'mech']
            
        # Ensure fallback
        for col in self.train_in:
            if col not in df.columns:
                df[col] = 0.0

        self.train_out = [f'log10_{c}' for c in self.output_cols]
        self.df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=self.train_in + self.train_out).reset_index(drop=True)
        return self.df

    def get_splits(self):
        if self.df is None:
            self.load_and_standardize()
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
