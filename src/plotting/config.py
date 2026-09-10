import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in [REPO_ROOT, SRC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from data_loader import UnifiedDataLoader, CLASS_MEAN_VS30
from utils import DEVICE

# ==========================================
# 1. CONFIGURATION
# ==========================================
ACTIVE_MODEL_PATH = 'results/models/tabnet/source_model_tabnet.zip'
MODEL_TYPE = 'tabnet'  
DATASET_TYPE = 'nga'   

PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def pfloat(col):
    import re
    m = re.search(r"(\d+\.?\d*)", str(col))
    return float(m.group(1)) if m else float(col)

def eval_scaled(y_true_s, y_pred_s, sy, label):
    yt = sy.inverse_transform(y_true_s)
    yp = sy.inverse_transform(y_pred_s)
    yt_org = 10 ** yt
    yp_org = 10 ** yp
    

    return {
        'label': label,
        'mae': float(mean_absolute_error(yt, yp)),
        'mse': float(mean_squared_error(yt, yp)),
        'rmse': float(np.sqrt(mean_squared_error(yt, yp))),
        'mape': float(np.mean(np.abs((yt_org - yp_org) / (yt_org + 1e-12))) * 100),
        'y_true_log': yt,
        'y_pred_log': yp,
    }

def _mechanism_label(mech):
    try:
        m = float(mech)
        if m == 1: return 'Normal'
        if m == 2: return 'Reverse'
        if -180.0 <= m < -135.0 or 135.0 < m <= 180.0:
            return 'Strike Slip'
        if -135.0 <= m < -90.0:
            return 'Normal-Oblique'
        if -90.0 <= m <= -45.0:
            return 'Normal'
        if -45.0 < m < 45.0:
            return 'Strike Slip'
        if 45.0 <= m < 90.0:
            return 'Reverse'
        if 90.0 < m <= 135.0:
            return 'Reverse-Oblique'
    except:
        pass
    return 'Strike Slip'

def _eda_frame(df, is_source=False):
    out = df.copy()
    def _find_col(candidates):
        for c in candidates:
            if c in out.columns:
                return out[c]
        return pd.Series(np.nan, index=out.index)

    out['Magnitude_for_EDA'] = pd.to_numeric(_find_col(['mag', 'Earthquake Magnitude', 'Magnitude', 'M']), errors='coerce')
    out['Rjb_for_EDA'] = pd.to_numeric(_find_col(['dist', 'Joyner-Boore Dist. (km)', 'Joyner_Boore_Rjb', 'RJB']), errors='coerce')
    out['Vs30_for_EDA'] = pd.to_numeric(_find_col(['vs30', 'Vs30 (m/s) selected for analysis', 'Vs30Sc']), errors='coerce')
    out['Depth_for_EDA'] = pd.to_numeric(_find_col(['depth', 'Hypocenter Depth (km)', 'Evdepth_km_']), errors='coerce')
    
    mech_s = _find_col(['mech', 'Mechanism Based on Rake Angle', 'Fault_Mechanisc', 'FM_Type'])
    if not mech_s.isna().all():
        out['Mechanism_Class'] = mech_s.apply(_mechanism_label)
    else:
        out['Mechanism_Class'] = 'Unknown'
        
    def classify_vs30(v):
        if pd.isna(v): return 'Unknown'
        if v >= 1500: return 'A'
        if v >= 760: return 'B'
        if v >= 360: return 'C'
        if v >= 180: return 'D'
        return 'E'
    out['NEHRP_Class'] = out['Vs30_for_EDA'].apply(classify_vs30)
    
    return out.dropna(subset=['Magnitude_for_EDA', 'Rjb_for_EDA', 'Vs30_for_EDA'])

def load_evaluation_data():
    print(f'--- Loading Configuration ---')
    print(f'Model Path : {ACTIVE_MODEL_PATH}')
    print(f'Model Type : {MODEL_TYPE}')
    print(f'Dataset    : {DATASET_TYPE}')

    if not os.path.exists(ACTIVE_MODEL_PATH):
        raise FileNotFoundError(f'Error: Model not found at {ACTIVE_MODEL_PATH}')

    expected_in_dim = None
    expected_out_dim = None
    if MODEL_TYPE == 'tabnet':
        import zipfile, json
        try:
            with zipfile.ZipFile(ACTIVE_MODEL_PATH) as z:
                if 'model_params.json' in z.namelist():
                    p = json.loads(z.read('model_params.json').decode('utf-8'))
                    expected_in_dim = p.get('init_params', {}).get('input_dim')
                    expected_out_dim = p.get('init_params', {}).get('output_dim')
        except Exception:
            pass

    loader = UnifiedDataLoader(DATASET_TYPE, is_tabnet=(MODEL_TYPE == 'tabnet'), input_dim=expected_in_dim, output_dim=expected_out_dim)
    df_clean = loader.load_and_standardize()
    splits = loader.get_splits()

    X_tr, X_val, X_te = splits['X_train'], splits['X_val'], splits['X_test']
    y_tr, y_val, y_te = splits['y_train'], splits['y_val'], splits['y_test']
    idx_te = splits['idx_test']
    
    df_test = df_clean.iloc[idx_te].reset_index(drop=True)
    
    periods = np.array(splits['periods'])
    has_pgv = 'log10_pgv' in splits['output_cols']
    offset = 2 if has_pgv else 1
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    # Are we evaluating a TabNet transfer model?
    if MODEL_TYPE == 'tabnet' and DATASET_TYPE == 'him':
        loader_nga = UnifiedDataLoader('nga', is_tabnet=True)
        loader_nga.load_and_standardize()
        nga_splits = loader_nga.get_splits()
        scaler_X.fit(nga_splits['X_train'])
        
        target_indices_to_keep = [i for i, c in enumerate(nga_splits['output_cols']) if c in splits['output_cols']]
        scaler_y.fit(nga_splits['y_train'][:, target_indices_to_keep])
    else:
        scaler_X.fit(X_tr)
        scaler_y.fit(y_tr)

    X_te_scaled = scaler_X.transform(X_te)
    y_te_scaled = scaler_y.transform(y_te)
    X_tr_scaled = scaler_X.transform(X_tr)

    print('Loading model and generating predictions...')
    input_dim = splits['input_dim']
    output_dim = splits['output_dim']
    
    # Pre-configure polynomial transformer if needed
    uses_poly = MODEL_TYPE in ['cgan', 'vae', 'cvae', 'pca_ann']
    if uses_poly:
        poly_transformer = PolynomialFeatures(degree=3, include_bias=False)
        # We need to fit it to get the correct output dimension
        poly_transformer.fit(X_tr_scaled) 
        input_dim_actual = poly_transformer.n_output_features_
    else:
        poly_transformer = None
        input_dim_actual = input_dim
    
    if MODEL_TYPE == 'tabnet':
        from pytorch_tabnet.tab_model import TabNetRegressor
        model = TabNetRegressor(device_name='cuda' if torch.cuda.is_available() else 'cpu', verbose=0)
        model.load_model(ACTIVE_MODEL_PATH)
        
        def predict_fn(x_scaled):
            return model.predict(x_scaled.astype(np.float32))

    elif MODEL_TYPE == 'ann':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from ann import ANNRegressor, ANN_CONFIG
        model = ANNRegressor(input_dim, output_dim, ANN_CONFIG['hidden_dims'], ANN_CONFIG['dropout']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'lstm':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from lstm import LSTMRegressor, LSTM_CONFIG
        static_output_dim = 2 if has_pgv else 1
        seq_len = output_dim - static_output_dim
        model = LSTMRegressor(input_dim, static_output_dim, seq_len, LSTM_CONFIG).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'gan':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from gan import Generator, GAN_CONFIG
        model = Generator(input_dim, GAN_CONFIG['noise_dim'], output_dim, GAN_CONFIG['g_hidden_dims']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['netG_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
                z = torch.randn(x_t.size(0), GAN_CONFIG['noise_dim'], device=DEVICE)
                return model(x_t, z).cpu().numpy()
                
    elif MODEL_TYPE == 'bnn':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from bnn import BNNRegressor, BNN_CONFIG
        model = BNNRegressor(input_dim, output_dim, BNN_CONFIG['hidden_dims'], BNN_CONFIG['dropout']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'cgan':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from cgan import Generator, CGAN_CONFIG
        model = Generator(input_dim_actual, output_dim, CGAN_CONFIG).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['g_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                # Apply polynomial expansion internally so SHAP only sees 6 inputs
                if poly_transformer:
                    x_scaled = poly_transformer.transform(x_scaled)
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'vae':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from vae import VAERegressor, VAE_CONFIG
        model = VAERegressor(input_dim_actual, output_dim, VAE_CONFIG).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                if poly_transformer:
                    x_scaled = poly_transformer.transform(x_scaled)
                x_t = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
                return model(x_t)[0].cpu().numpy()

    elif MODEL_TYPE == 'cvae':
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from cvae import CAERegressor, CAE_CONFIG
        model = CAERegressor(input_dim_actual, output_dim, CAE_CONFIG).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                if poly_transformer:
                    x_scaled = poly_transformer.transform(x_scaled)
                return model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    elif MODEL_TYPE == 'pca_ann':
        import joblib
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
        from pca import PCARegressor, CONFIG as PCA_CONFIG
        
        # Load PCA metadata
        pca_meta_path = Path(ACTIVE_MODEL_PATH).parent / f'pca_metadata_{DATASET_TYPE}.joblib'
        if not pca_meta_path.exists():
            raise FileNotFoundError(f"PCA metadata not found at {pca_meta_path}. Run src/pca.py first.")
        
        meta = joblib.load(pca_meta_path)
        pca_obj = meta['pca']
        scaler_y_train = meta['scaler_y'] 
        n_comp = meta['n_components']
        
        model = PCARegressor(input_dim_actual, n_comp, PCA_CONFIG['hidden_dims'], PCA_CONFIG['dropout']).to(DEVICE)
        checkpoint = torch.load(ACTIVE_MODEL_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        def predict_fn(x_scaled):
            with torch.no_grad():
                if poly_transformer:
                    x_scaled = poly_transformer.transform(x_scaled)
                pred_pca = model(torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                return pca_obj.inverse_transform(pred_pca)
                
    else:
        raise NotImplementedError(f"Model loading logic not implemented for MODEL_TYPE={MODEL_TYPE}")

    y_pred_scaled = predict_fn(X_te_scaled)
    ev = eval_scaled(y_te_scaled, y_pred_scaled, scaler_y, f"{MODEL_TYPE.upper()} - {DATASET_TYPE.upper()}")

    return {
        'model': model,
        'predict_fn': predict_fn,
        'poly': None, # We set poly to None here so explain.py doesn't expand feature names manually
        'ev': ev,
        'periods': periods,
        'offset': offset,
        'has_pgv': has_pgv,
        'df_clean': df_clean,
        'df_test': df_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'X_tr_scaled': X_tr_scaled, # These are now strictly 6 features
        'X_te_scaled': X_te_scaled, # These are now strictly 6 features
        'y_te_scaled': y_te_scaled,
        'output_cols': splits['output_cols'],
        'input_cols': splits['input_cols']
    }

def build_input_vector(input_cols, mag=6.5, dist=20.0, mech=0.0, vs30=None, cls='B', depth=10.0):
    if vs30 is None:
        vs30 = CLASS_MEAN_VS30.get(cls, 1067.7)
    
    val_map = {
        'mag': mag,
        'dist': dist,
        'log10_dist': np.log10(dist) if dist > 0 else 0,
        'log10_vs30': np.log10(vs30) if vs30 > 0 else 0,
        'log10_Rjb': np.log10(dist) if dist > 0 else 0,
        'log10_Vs30': np.log10(vs30) if vs30 > 0 else 0,
        'vs30': vs30,
        'mech': mech,
        'depth': depth,
        'Mech_0': 1.0 if mech == 0 else 0.0,
        'Mech_1': 1.0 if mech == 1 else 0.0,
        'Mech_2': 1.0 if mech == 2 else 0.0,
        'Mech_3': 1.0 if mech == 3 else 0.0,
    }
    
    site_map = {'A':1, 'B':2, 'C':3, 'D':4, 'E':5}
    s_idx = site_map.get(cls, 2)
    for i in range(1, 6): val_map[f'Site_{i}'] = 1.0 if s_idx == i else 0.0

    
    # Strictly follow the input_cols order provided by the loader
    arr = []
    for c in input_cols:
        if c in val_map:
            arr.append(val_map[c])
        else:
            arr.append(0.0)
    return np.array([arr], dtype=np.float32)
