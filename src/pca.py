import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import joblib
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA

from data_loader import load_dataset
from utils import DEVICE, evaluate_predictions

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/pca_ann'
DATASET_NAME = 'nga'
CONFIG = {
    'hidden_dims': [1024, 768, 512, 256],
    'dropout': 0.1,
    'lr': 0.0005,
    'batch_size': 128,
    'weight_decay': 1e-5,
    'variance_retained': 0.9999
}
MAX_EPOCHS = 200
PATIENCE = 50

# --- Workflow Flags ---
FORCE_RETRAIN = False
CONTINUE_TRAINING = True

# -----------------------------
# Model Architecture
# -----------------------------

class PCARegressor(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims, dropout=0.1):
        super(PCARegressor, self).__init__()
        layers = []
        curr_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# -----------------------------
# Main Script
# -----------------------------

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Load standardized data bundle
    data = load_dataset(DATASET_NAME)
    
    X_tr, X_val, X_te = data['X_train'], data['X_val'], data['X_test']
    y_tr, y_val, y_te = data['y_train'], data['y_val'], data['y_test']

    # Polynomial Features
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)
    
    scaler_X = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    X_val_s = scaler_X.transform(X_val_poly)
    X_te_s = scaler_X.transform(X_te_poly)
    
    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_tr)
    y_val_s = scaler_y.transform(y_val)
    y_te_s = scaler_y.transform(y_te)

    # Fit PCA on SCALED outputs
    pca = PCA(n_components=CONFIG['variance_retained'])
    y_tr_pca = pca.fit_transform(y_tr_s)
    y_val_pca = pca.transform(y_val_s)
    
    n_components = pca.n_components_
    print(f"PCA retained {n_components} components explaining {np.sum(pca.explained_variance_ratio_)*100:.2f}% variance.")

    # Save PCA and scalers for plotting suite
    pca_meta_path = os.path.join(MODEL_SAVE_DIR, f'pca_metadata_{DATASET_NAME}.joblib')
    joblib.dump({'pca': pca, 'scaler_X': scaler_X, 'scaler_y': scaler_y, 'poly': poly, 'n_components': n_components}, pca_meta_path)

    model_path = os.path.join(MODEL_SAVE_DIR, f'pca_ann_model_{DATASET_NAME}.pt')
    model = PCARegressor(X_tr_s.shape[1], n_components, CONFIG['hidden_dims'], CONFIG['dropout']).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    criterion = nn.MSELoss()

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        print(f"Loading existing PCA-ANN model: {model_path}")
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        should_train = False

    if should_train:
        print(f"Training PCA-ANN for {DATASET_NAME}...")
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_pca, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_pca_t = torch.tensor(y_val_pca, dtype=torch.float32, device=DEVICE)

        best_val = float('inf')
        wait = 0
        best_state = None

        for epoch in range(MAX_EPOCHS):
            model.train()
            for xb, yb in dl:
                if xb.size(0) == 1: continue 
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                yp = model(xb)
                loss = criterion(yp, yb)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                vyp = model(X_val_t)
                val_loss = criterion(vyp, y_val_pca_t).item()

            scheduler.step(val_loss)
            
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Val MSE: {val_loss:.6f}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

        if best_state:
            model.load_state_dict(best_state)
            torch.save({'model_state_dict': best_state}, model_path)

    # Reconstruct from PCA
    model.eval()
    with torch.no_grad():
        pred_te_pca = model(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    pred_te_s = pca.inverse_transform(pred_te_pca)
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, f"PCA-ANN - {DATASET_NAME.upper()} Test Evaluation")

if __name__ == '__main__':
    main()
