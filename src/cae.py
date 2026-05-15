import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from data_loader import load_data, get_train_val_test_split
from utils import (
    DEVICE, evaluate_predictions, log_domain_mse_loss, 
    spectral_smoothness_penalty_from_scaled
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/cae'
CAE_CONFIG = {
    'enc_hidden_dims': [1024, 768, 512],
    'dec_hidden_dims': [512, 768, 1024],
    'latent_dim': 128,
    'dropout': 0.05,
    'lr': 0.001,
    'batch_size': 128,
    'weight_decay': 1e-4,
    'smoothness_lambda': 0.03,
}
CAE_MAX_EPOCHS = 400
CAE_PATIENCE = 50

# --- Workflow Flags ---
FORCE_RETRAIN = True
CONTINUE_TRAINING = False

# -----------------------------
# Model Architecture
# -----------------------------

class CAERegressor(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(CAERegressor, self).__init__()
        
        # Encoder mapping input features to a compressed latent representation
        enc_layers = []
        curr_dim = input_dim
        for h in config['enc_hidden_dims']:
            enc_layers.append(nn.Linear(curr_dim, h))
            enc_layers.append(nn.BatchNorm1d(h))
            enc_layers.append(nn.GELU())
            enc_layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        
        self.bottleneck = nn.Linear(curr_dim, config['latent_dim'])
        
        # Decoder conditionally generating the targets based on the latent space AND original inputs
        dec_layers = []
        curr_dim = config['latent_dim'] + input_dim
        for h in config['dec_hidden_dims']:
            dec_layers.append(nn.Linear(curr_dim, h))
            dec_layers.append(nn.BatchNorm1d(h))
            dec_layers.append(nn.GELU())
            dec_layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
        dec_layers.append(nn.Linear(curr_dim, output_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        h = self.encoder(x)
        z = self.bottleneck(h)
        # Condition the decoder on both the latent features and the initial inputs
        hz = torch.cat([z, x], dim=1)
        out = self.decoder(hz)
        return out

# -----------------------------
# Main Script
# -----------------------------

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Load data
    df_clean, period_cols = load_data()

    # Using the optimized feature set including hypocentral distance
    input_cols = ['Magnitude', 'log10_R_hyp', 'Fault', 'log10_Vs30', 'Depth']
    output_cols = [f'log10_{p}' for p in period_cols]

    X = df_clean[input_cols].values
    y = df_clean[output_cols].values
    
    X_tr, X_val, X_te, y_tr, y_val, y_te, _, _, _ = get_train_val_test_split(X, y)

    # 1. Polynomial Features
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)

    # 2. Fit scalers
    scaler_X, scaler_y = StandardScaler(), StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    y_tr_s = scaler_y.fit_transform(y_tr)
    
    X_val_s = scaler_X.transform(X_val_poly)
    y_val_s = scaler_y.transform(y_val)
    X_te_s = scaler_X.transform(X_te_poly)
    y_te_s = scaler_y.transform(y_te)

    model_path = os.path.join(MODEL_SAVE_DIR, 'cae_model.pt')
    model = CAERegressor(X_tr_s.shape[1], len(output_cols), CAE_CONFIG).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=CAE_CONFIG['lr'], weight_decay=CAE_CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        print(f"Loading existing CAE model: {model_path}")
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        if not CONTINUE_TRAINING:
            print("Evaluation only (set CONTINUE_TRAINING=True to train further).")
            should_train = False
        else:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"Continuing training for {CAE_MAX_EPOCHS} epochs...")

    if should_train:
        print(f"Training CAE model with {len(output_cols)} targets...")
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=CAE_CONFIG['batch_size'], shuffle=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

        best_val = float('inf')
        wait = 0
        best_state = None

        for epoch in range(CAE_MAX_EPOCHS):
            model.train()
            train_loss = 0.0
            for xb, yb in dl:
                # BatchNorm requires more than 1 sample
                if xb.size(0) == 1: continue 
                
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                
                yp = model(xb)
                loss = log_domain_mse_loss(yp, yb, scaler_y) + \
                       CAE_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(yp, scaler_y, 0)
                
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            model.eval()
            with torch.no_grad():
                vyp = model(X_val_t)
                val_loss = log_domain_mse_loss(vyp, y_val_t, scaler_y) + \
                           CAE_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 0)
                val_loss = val_loss.item()

            scheduler.step(val_loss)
            
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Train Loss: {train_loss/len(dl):.6f} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= CAE_PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            model.load_state_dict(best_state)
            torch.save({
                'model_state_dict': best_state,
                'optimizer_state_dict': optimizer.state_dict(),
            }, model_path)
            print(f"Model saved to {model_path}")

    # Final Evaluation
    model.eval()
    with torch.no_grad():
        x_te_t = torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)
        pred_te_s = model(x_te_t).cpu().numpy()
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, "CAE Model Test Evaluation")

if __name__ == '__main__':
    main()