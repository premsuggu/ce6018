import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from data_loader import load_dataset
from utils import (
    DEVICE, evaluate_predictions, log_domain_mse_loss, 
    spectral_smoothness_penalty_from_scaled
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/cgan'
DATASET_NAME = 'nga'
CGAN_CONFIG = {
    'g_hidden_dims': [1024, 768, 512, 256],
    'd_hidden_dims': [512, 256, 128],
    'dropout': 0.1,
    'lr_g': 0.0002,
    'lr_d': 0.0001,
    'batch_size': 128,
    'weight_decay': 1e-5,
    'lambda_mse': 100.0,
    'smoothness_lambda': 0.1, # Increased for physical consistency
}
CGAN_MAX_EPOCHS = 200
CGAN_PATIENCE = 40

# --- Workflow Flags ---
FORCE_RETRAIN = False
CONTINUE_TRAINING = True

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
        return self.network(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(Discriminator, self).__init__()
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
    
    # Load standardized data bundle
    data = load_dataset(DATASET_NAME)
    
    X_tr, X_val, X_te = data['X_train'], data['X_val'], data['X_test']
    y_tr, y_val, y_te = data['y_train'], data['y_val'], data['y_test']

    # Polynomial Mapping
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)

    # Fit scalers
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    y_tr_s = scaler_y.fit_transform(y_tr)
    X_val_s = scaler_X.transform(X_val_poly)
    y_val_s = scaler_y.transform(y_val)
    X_te_s = scaler_X.transform(X_te_poly)
    y_te_s = scaler_y.transform(y_te)

    model_path = os.path.join(MODEL_SAVE_DIR, f'cgan_model_{DATASET_NAME}.pt')
    generator = Generator(X_tr_s.shape[1], data['output_dim'], CGAN_CONFIG).to(DEVICE)
    discriminator = Discriminator(X_tr_s.shape[1], data['output_dim'], CGAN_CONFIG).to(DEVICE)
    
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
            print("Evaluation only.")
            should_train = False

    if should_train:
        print(f"Training CGAN model for {DATASET_NAME} with {data['output_dim']} targets...")
        ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
        dl = DataLoader(ds, batch_size=CGAN_CONFIG['batch_size'], shuffle=True, drop_last=True)
        
        X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
        y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

        best_val, wait = float('inf'), 0
        best_g_state = None

        for epoch in range(CGAN_MAX_EPOCHS):
            generator.train()
            discriminator.train()
            
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                batch_size = xb.size(0)
                
                real_labels = torch.ones(batch_size, 1, device=DEVICE)
                fake_labels = torch.zeros(batch_size, 1, device=DEVICE)

                # 1. Train Discriminator
                optim_d.zero_grad()
                pred_real = discriminator(xb, yb)
                loss_d_real = criterion_gan(pred_real, real_labels)
                y_fake = generator(xb)
                pred_fake = discriminator(xb, y_fake.detach())
                loss_d_fake = criterion_gan(pred_fake, fake_labels)
                loss_d = (loss_d_real + loss_d_fake) / 2
                loss_d.backward()
                optim_d.step()

                # 2. Train Generator
                optim_g.zero_grad()
                pred_fake_g = discriminator(xb, y_fake)
                loss_g_gan = criterion_gan(pred_fake_g, real_labels)
                loss_g_mse = log_domain_mse_loss(y_fake, yb, scaler_y)
                loss_g_smooth = spectral_smoothness_penalty_from_scaled(y_fake, scaler_y, 0)
                
                loss_g = loss_g_gan + CGAN_CONFIG['lambda_mse'] * (loss_g_mse + CGAN_CONFIG['smoothness_lambda'] * loss_g_smooth)
                loss_g.backward()
                optim_g.step()

            generator.eval()
            with torch.no_grad():
                vyp = generator(X_val_t)
                val_mse = log_domain_mse_loss(vyp, y_val_t, scaler_y)
                val_smooth = spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 0)
                val_loss = (val_mse + CGAN_CONFIG['smoothness_lambda'] * val_smooth).item()

            scheduler_g.step(val_loss)
            
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:03d} | Val Loss: {val_loss:.6f}")

            if val_loss < best_val - 1e-5:
                best_val, wait = val_loss, 0
                best_g_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                best_d_state = {k: v.detach().clone() for k, v in discriminator.state_dict().items()}
            else:
                wait += 1
                if wait >= CGAN_PATIENCE:
                    break

        if best_g_state:
            generator.load_state_dict(best_g_state)
            discriminator.load_state_dict(best_d_state)
            torch.save({
                'g_state_dict': best_g_state,
                'd_state_dict': best_d_state,
            }, model_path)

    # Final Evaluation
    generator.eval()
    with torch.no_grad():
        pred_te_s = generator(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, f"CGAN - {DATASET_NAME.upper()} Test Evaluation")

if __name__ == '__main__':
    main()
