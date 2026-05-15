import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA

from data_loader import load_data, get_train_val_test_split
from utils import DEVICE, evaluate_predictions

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/pca_ann'
CONFIG = {
    'hidden_dims': [1024, 768, 512, 256],
    'dropout': 0.1,
    'lr': 0.001,
    'batch_size': 128,
    'weight_decay': 1e-5,
    'variance_retained': 0.9999
}
MAX_EPOCHS = 400
PATIENCE = 50

# --- Workflow Flags ---
FORCE_RETRAIN = True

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
            layers.append(nn.BatchNorm1d(h))  # Added BatchNorm for faster/stable convergence
            layers.append(nn.GELU())         # GELU instead of ReLU for smoother gradients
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
    
    # Load data
    df_clean, period_cols = load_data()

    input_cols = ['Magnitude', 'log10_R_hyp', 'Fault', 'log10_Vs30', 'Depth']
    output_cols = [f'log10_{p}' for p in period_cols]

    X = df_clean[input_cols].values
    y = df_clean[output_cols].values
    
    X_tr, X_val, X_te, y_tr, y_val, y_te, _, _, _ = get_train_val_test_split(X, y)

    # 1. Polynomial Features & Scale inputs
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)
    
    scaler_X = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    X_val_s = scaler_X.transform(X_val_poly)
    X_te_s = scaler_X.transform(X_te_poly)
    
    # 2. Scale outputs
    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_tr)
    y_val_s = scaler_y.transform(y_val)
    y_te_s = scaler_y.transform(y_te)

    # 3. Fit PCA on SCALED outputs
    pca = PCA(n_components=CONFIG['variance_retained'])
    y_tr_pca = pca.fit_transform(y_tr_s)
    y_val_pca = pca.transform(y_val_s)
    
    n_components = pca.n_components_
    print(f"PCA retained {n_components} components explaining {np.sum(pca.explained_variance_ratio_)*100:.2f}% variance.")

    model_path = os.path.join(MODEL_SAVE_DIR, 'pca_ann_model.pt')
    model = PCARegressor(X_tr_s.shape[1], n_components, CONFIG['hidden_dims'], CONFIG['dropout']).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    criterion = nn.MSELoss()

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        should_train = False

    if should_train:
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_pca, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_pca_t = torch.tensor(y_val_pca, dtype=torch.float32, device=DEVICE)

        best_val = float('inf')
        wait = 0
        best_state = None

        print(f"Training PCA-ANN mapping {len(input_cols)} inputs -> {n_components} PCs...")
        for epoch in range(MAX_EPOCHS):
            model.train()
            
            # Using batch norm requires > 1 inputs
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
                print(f"Epoch {epoch+1:03d} | Val MSE: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            model.load_state_dict(best_state)
            torch.save({
                'model_state_dict': best_state,
                'optimizer_state_dict': optimizer.state_dict(),
            }, model_path)
            print(f"Model saved to {model_path}")

    # 4. Final Evaluation
    model.eval()
    with torch.no_grad():
        pred_te_pca = model(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        
    # Reconstruct from PCA
    pred_te_s = pca.inverse_transform(pred_te_pca)
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, "PCA-ANN Model Test Evaluation")

if __name__ == '__main__':
    main()