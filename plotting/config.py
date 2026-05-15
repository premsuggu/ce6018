import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_loader import UnifiedDataLoader, CLASS_MEAN_VS30
from utils import DEVICE

# ==========================================
# 1. CONFIGURATION
# ==========================================
ACTIVE_MODEL_PATH = os.path.join('results', 'models', 'ann', 'ann_model_esm.pt')
MODEL_TYPE = 'ann'  # 'tabnet', 'ann', 'lstm', 'cgan', etc.
DATASET_TYPE = 'esm'   # 'nga' (Source), 'him' (Transfer), or 'esm'

PLOTS_DIR = Path('plots')
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def pfloat(col): return float(col.split('_')[1]) # Since it's sa_0.010 now

def eval_scaled(y_true_s, y_pred_s, sy, label):
    yt = sy.inverse_transform(y_true_s)
    yp = sy.inverse_transform(y_pred_s)
    yt_org = 10 ** yt
    yp_org = 10 ** yp
    return {
        'label': label,
        'r2': float(r2_score(yt, yp)),
        'mae': float(mean_absolute_error(yt, yp)),
        'mse': float(mean_squared_error(yt, yp)),
        'rmse': float(np.sqrt(mean_squared_error(yt, yp))),
        'mape': float(np.mean(np.abs((yt_org - yp_org) / (yt_org + 1e-12))) * 100),
        'r2_per_output': [float(r2_score(yt[:, i], yp[:, i])) for i in range(yt.shape[1])],
        'y_true_log': yt,
        'y_pred_log': yp,
    }

def _mechanism_label(mech):
    try:
        m = float(mech)
        if -135.0 <= m <= -45.0: return 'Normal'
        if 45.0 <= m <= 135.0: return 'Thrust'
        if m == 1: return 'Normal'
        if m == 2: return 'Thrust'
    except:
        pass
    return 'Strike slip'

def _eda_frame(df, is_source=False):
    out = df.copy()
    out['Magnitude_for_EDA'] = pd.to_numeric(out.get('mag', np.nan), errors='coerce')
    out['Rjb_for_EDA'] = pd.to_numeric(out.get('dist', np.nan), errors='coerce')
    out['Vs30_for_EDA'] = pd.to_numeric(out.get('vs30', np.nan), errors='coerce')
    out['Depth_for_EDA'] = pd.to_numeric(out.get('depth', np.nan), errors='coerce')
    if 'mech' in out.columns:
        out['Mechanism_Class'] = out['mech'].apply(_mechanism_label)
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

    loader = UnifiedDataLoader(DATASET_TYPE)
    df_clean = loader.load_and_standardize()
    splits = loader.get_splits()

    X_tr, X_val, X_te = splits['X_train'], splits['X_val'], splits['X_test']
    y_tr, y_val, y_te = splits['y_train'], splits['y_val'], splits['y_test']
    idx_te = splits['idx_test']
    
    df_test = df_clean.iloc[idx_te].reset_index(drop=True)
    
    periods = np.array(splits['periods'])
    has_pgv = 'pgv' in splits['output_cols']
    offset = 2 if has_pgv else 1
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    # Are we evaluating a TabNet transfer model?
    if MODEL_TYPE == 'tabnet' and DATASET_TYPE == 'him':
        loader_nga = UnifiedDataLoader('nga')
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
                
    else:
        raise NotImplementedError(f"Model loading logic not implemented for MODEL_TYPE={MODEL_TYPE}")

    y_pred_scaled = predict_fn(X_te_scaled)
    ev = eval_scaled(y_te_scaled, y_pred_scaled, scaler_y, f"{MODEL_TYPE.upper()} - {DATASET_TYPE.upper()}")

    return {
        'model': model,
        'predict_fn': predict_fn,
        'ev': ev,
        'periods': periods,
        'offset': offset,
        'has_pgv': has_pgv,
        'df_clean': df_clean,
        'df_test': df_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'X_tr_scaled': X_tr_scaled,
        'X_te_scaled': X_te_scaled,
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
        'vs30': vs30,
        'log10_vs30': np.log10(vs30) if vs30 > 0 else 0,
        'mech': mech,
        'depth': depth,
        'log10_depth': np.log10(depth) if depth > 0 else 0
    }
    
    arr = []
    for c in input_cols:
        if c in val_map:
            arr.append(val_map[c])
        else:
            arr.append(0.0)
    return np.array([arr], dtype=np.float32)
