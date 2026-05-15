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
MODEL_SAVE_DIR = 'results/models/vae'
VAE_CONFIG = {
    'enc_hidden_dims': [1024, 512, 256],
    'dec_hidden_dims': [256, 512, 1024],
    'latent_dim': 64,
    'dropout': 0.05,
    'lr': 0.001,
    'batch_size': 128,
    'weight_decay': 1e-4,
    'smoothness_lambda': 0.05,
    'kld_weight': 1e-5,  # Push for higher reconstruction capability
}
VAE_MAX_EPOCHS = 400
VAE_PATIENCE = 50

# --- Workflow Flags ---
FORCE_RETRAIN = True

# -----------------------------
# Model Architecture
# -----------------------------

class VAERegressor(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(VAERegressor, self).__init__()
        
        # Encoder
        enc_layers = []
        curr_dim = input_dim
        for h in config['enc_hidden_dims']:
            enc_layers.append(nn.Linear(curr_dim, h))
            enc_layers.append(nn.BatchNorm1d(h))
            enc_layers.append(nn.GELU())
            enc_layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        
        self.fc_mu = nn.Linear(curr_dim, config['latent_dim'])
        self.fc_logvar = nn.Linear(curr_dim, config['latent_dim'])
        
        # Decoder (Conditional)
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

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, x):
        hz = torch.cat([z, x], dim=1)
        return self.decoder(hz)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        out = self.decode(z, x)
        return out, mu, logvar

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

    model_path = os.path.join(MODEL_SAVE_DIR, 'vae_model.pt')
    model = VAERegressor(X_tr_s.shape[1], len(output_cols), VAE_CONFIG).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=VAE_CONFIG['lr'], weight_decay=VAE_CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        should_train = False

    if should_train:
        print(f"Training VAE model with {len(output_cols)} targets...")
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=VAE_CONFIG['batch_size'], shuffle=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

        best_val, wait = float('inf'), 0
        best_state = None

        for epoch in range(VAE_MAX_EPOCHS):
            model.train()
            train_recons = 0.0
            for xb, yb in dl:
                if xb.size(0) == 1: continue 
                
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                yp, mu, logvar = model(xb)
                
                recon_loss = log_domain_mse_loss(yp, yb, scaler_y) + \
                             VAE_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(yp, scaler_y, 0)
                
                kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                kld_loss = kld_loss / xb.size(0)
                
                loss = recon_loss + VAE_CONFIG['kld_weight'] * kld_loss
                loss.backward()
                optimizer.step()
                
                train_recons += recon_loss.item()
                
            model.eval()
            with torch.no_grad():
                vyp, v_mu, v_logvar = model(X_val_t)
                val_recon = log_domain_mse_loss(vyp, y_val_t, scaler_y) + \
                           VAE_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 0)
                
                v_kld = -0.5 * torch.sum(1 + v_logvar - v_mu.pow(2) - v_logvar.exp()) / X_val_t.size(0)
                val_loss = (val_recon + VAE_CONFIG['kld_weight'] * v_kld).item()

            scheduler.step(val_loss)
            
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Val Loss: {val_loss:.6f} | Val Recon: {val_recon.item():.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= VAE_PATIENCE:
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
        mu, _ = model.encode(x_te_t)
        # Using mu directly serves as the most likely robust response mapping 
        pred_te_s = model.decode(mu, x_te_t).cpu().numpy()
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, "VAE Model Test Evaluation")

if __name__ == '__main__':
    main()