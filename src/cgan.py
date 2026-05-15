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
MODEL_SAVE_DIR = 'results/models/cgan'
CGAN_CONFIG = {
    'g_hidden_dims': [1024, 768, 512, 256],
    'd_hidden_dims': [512, 256, 128],
    'dropout': 0.05,
    'lr_g': 0.0005,
    'lr_d': 0.0005,
    'batch_size': 128,
    'weight_decay': 1e-4,
    'lambda_mse': 100.0,
    'smoothness_lambda': 0.03,
}
CGAN_MAX_EPOCHS = 350
CGAN_PATIENCE = 40

# --- Workflow Flags ---
FORCE_RETRAIN = True
CONTINUE_TRAINING = False

# -----------------------------
# Model Architecture
# -----------------------------

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(Generator, self).__init__()
        layers = []
        curr_dim = input_dim
        for h in config['g_hidden_dims']:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # We drop the noise vector z and condition entirely on x (mapping strictly for deterministic regression constraint)
        return self.network(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(Discriminator, self).__init__()
        # Discriminator takes [x, y] concatenated
        curr_dim = input_dim + output_dim
        layers = []
        for h in config['d_hidden_dims']:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.2))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return self.network(xy)

# -----------------------------
# Main Script
# -----------------------------

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Load data
    df_clean, period_cols = load_data()

    # Opting for Hypocentral distance combined with expanded polynomials to approach highly nonlinear boundary
    input_cols = ['Magnitude', 'log10_R_hyp', 'Fault', 'log10_Vs30', 'Depth']
    output_cols = [f'log10_{p}' for p in period_cols]

    X = df_clean[input_cols].values
    y = df_clean[output_cols].values
    
    X_tr, X_val, X_te, y_tr, y_val, y_te, _, _, _ = get_train_val_test_split(X, y)

    # 1. Polynomial Mapping (Degree 3 to bump feature combinations up for high capacity G)
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)

    # 2. Fit scalers
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    y_tr_s = scaler_y.fit_transform(y_tr)
    
    X_val_s = scaler_X.transform(X_val_poly)
    y_val_s = scaler_y.transform(y_val)
    
    X_te_s = scaler_X.transform(X_te_poly)
    y_te_s = scaler_y.transform(y_te)

    model_path = os.path.join(MODEL_SAVE_DIR, 'cgan_model.pt')
    generator = Generator(X_tr_s.shape[1], len(output_cols), CGAN_CONFIG).to(DEVICE)
    discriminator = Discriminator(X_tr_s.shape[1], len(output_cols), CGAN_CONFIG).to(DEVICE)
    
    optim_g = optim.AdamW(generator.parameters(), lr=CGAN_CONFIG['lr_g'], weight_decay=CGAN_CONFIG['weight_decay'])
    optim_d = optim.AdamW(discriminator.parameters(), lr=CGAN_CONFIG['lr_d'], weight_decay=CGAN_CONFIG['weight_decay'])
    
    scheduler_g = optim.lr_scheduler.ReduceLROnPlateau(optim_g, mode='min', factor=0.7, patience=15)

    criterion_gan = nn.BCEWithLogitsLoss()

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        print(f"Loading existing CGAN model: {model_path}")
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        generator.load_state_dict(checkpoint['g_state_dict'])
        discriminator.load_state_dict(checkpoint['d_state_dict'])
        if not CONTINUE_TRAINING:
            print("Evaluation only (set CONTINUE_TRAINING=True to train further).")
            should_train = False
        else:
            optim_g.load_state_dict(checkpoint['optim_g_state_dict'])
            optim_d.load_state_dict(checkpoint['optim_d_state_dict'])
            print(f"Continuing training for {CGAN_MAX_EPOCHS} epochs...")

    if should_train:
        print(f"Training CGAN model with {len(output_cols)} targets...")
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=CGAN_CONFIG['batch_size'], shuffle=True, drop_last=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

        best_val, wait = float('inf'), 0
        best_g_state = None

        for epoch in range(CGAN_MAX_EPOCHS):
            generator.train()
            discriminator.train()
            
            epoch_g_loss = 0.0
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                batch_size = xb.size(0)
                
                real_labels = torch.ones(batch_size, 1, device=DEVICE)
                fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

                # ==========================
                # Train Discriminator
                # ==========================
                optim_d.zero_grad()
                
                # Real data pass
                pred_real = discriminator(xb, yb)
                loss_d_real = criterion_gan(pred_real, real_labels)
                
                # Fake data pass
                y_fake = generator(xb)
                pred_fake = discriminator(xb, y_fake.detach())
                loss_d_fake = criterion_gan(pred_fake, fake_labels)
                
                loss_d = (loss_d_real + loss_d_fake) / 2
                loss_d.backward()
                optim_d.step()

                # ==========================
                # Train Generator
                # ==========================
                optim_g.zero_grad()
                
                # We want the generator to fool the discriminator
                pred_fake_g = discriminator(xb, y_fake)
                loss_g_gan = criterion_gan(pred_fake_g, real_labels)
                
                # Combine with heavy MSE and smoothness constraints to enforce extreme regression fidelity
                loss_g_mse = log_domain_mse_loss(y_fake, yb, scaler_y)
                loss_g_smooth = spectral_smoothness_penalty_from_scaled(y_fake, scaler_y, 0)
                
                loss_g = loss_g_gan + CGAN_CONFIG['lambda_mse'] * loss_g_mse + \
                         CGAN_CONFIG['smoothness_lambda'] * CGAN_CONFIG['lambda_mse'] * loss_g_smooth
                         
                loss_g.backward()
                optim_g.step()
                
                epoch_g_loss += loss_g_mse.item()

            # Validation step (Evaluate strictly on raw MSE + Smoothness reconstruction capabilities)
            generator.eval()
            with torch.no_grad():
                vyp = generator(X_val_t)
                val_mse = log_domain_mse_loss(vyp, y_val_t, scaler_y)
                val_smooth = spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 0)
                val_loss = val_mse + CGAN_CONFIG['smoothness_lambda'] * val_smooth
                val_loss = val_loss.item()

            scheduler_g.step(val_loss)
            
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Val Loss (MSE+Smooth): {val_loss:.6f} | LR_G: {optim_g.param_groups[0]['lr']:.2e}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_g_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                best_d_state = {k: v.detach().clone() for k, v in discriminator.state_dict().items()}
            else:
                wait += 1
                if wait >= CGAN_PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_g_state:
            generator.load_state_dict(best_g_state)
            discriminator.load_state_dict(best_d_state)
            torch.save({
                'g_state_dict': best_g_state,
                'd_state_dict': best_d_state,
                'optim_g_state_dict': optim_g.state_dict(),
                'optim_d_state_dict': optim_d.state_dict(),
            }, model_path)
            print(f"CGAN Model saved to {model_path}")

    # Final Evaluation (Generator Test Predict)
    generator.eval()
    with torch.no_grad():
        pred_te_s = generator(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, "CGAN Model Test Evaluation")

if __name__ == '__main__':
    main()