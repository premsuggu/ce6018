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
    spectral_smoothness_penalty_from_scaled, scaled_to_log
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/cgan'
DATASET_NAME = 'ds03'
CGAN_CONFIG = {
    'g_hidden_dims': [1024, 1024, 768, 512, 256],
    'd_hidden_dims': [512, 512, 256, 128],
    'noise_dim': 64,
    'dropout': 0.1,
    'lr_g': 0.0001,
    'lr_d': 0.0001,
    'batch_size': 128,
    'weight_decay': 1e-5,
    'lambda_gp': 10.0,      # WGAN-GP gradient penalty weight
    'lambda_mse': 100.0,    # Weight for reconstruction loss
    'smoothness_lambda': 0.2, 
    'n_critic': 5,          # Number of discriminator updates per generator update
}
CGAN_MAX_EPOCHS = 200
CGAN_PATIENCE = 50

# -----------------------------
# Model Architecture
# -----------------------------

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.block(x))

class Generator(nn.Module):
    def __init__(self, input_dim, noise_dim, output_dim, config):
        super(Generator, self).__init__()
        layers = []
        curr_dim = input_dim + noise_dim
        
        # Initial projection
        layers.append(nn.Linear(curr_dim, config['g_hidden_dims'][0]))
        layers.append(nn.BatchNorm1d(config['g_hidden_dims'][0]))
        layers.append(nn.GELU())
        
        curr_dim = config['g_hidden_dims'][0]
        for h in config['g_hidden_dims'][1:]:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
            
        layers.append(nn.Linear(curr_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x, z):
        xz = torch.cat([x, z], dim=1)
        return self.network(xz)

class Discriminator(nn.Module):
    def __init__(self, input_dim, output_dim, config):
        super(Discriminator, self).__init__()
        curr_dim = input_dim + output_dim
        layers = []
        for h in config['d_hidden_dims']:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LayerNorm(h)) # LayerNorm is better for WGAN-GP
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.2))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return self.network(xy)

# -----------------------------
# WGAN-GP Helper
# -----------------------------

def compute_gradient_penalty(D, real_samples, fake_samples, conditions):
    """Calculates the gradient penalty loss for WGAN GP"""
    alpha = torch.rand((real_samples.size(0), 1), device=DEVICE)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(conditions, interpolates)
    fake = torch.ones((real_samples.size(0), 1), device=DEVICE, requires_grad=False)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

# -----------------------------
# Main Training Loop
# -----------------------------

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    data = load_dataset(DATASET_NAME)
    
    X_tr, X_val, X_te = data['X_train'], data['X_val'], data['X_test']
    y_tr, y_val, y_te = data['y_train'], data['y_val'], data['y_test']

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_tr_poly = poly.fit_transform(X_tr)
    X_val_poly = poly.transform(X_val)
    X_te_poly = poly.transform(X_te)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr_poly)
    y_tr_s = scaler_y.fit_transform(y_tr)
    X_val_s = scaler_X.transform(X_val_poly)
    y_val_s = scaler_y.transform(y_val)
    X_te_s = scaler_X.transform(X_te_poly)
    y_te_s = scaler_y.transform(y_te)

    model_path = os.path.join(MODEL_SAVE_DIR, f'cgan_model_{DATASET_NAME}.pt')
    generator = Generator(X_tr_s.shape[1], CGAN_CONFIG['noise_dim'], data['output_dim'], CGAN_CONFIG).to(DEVICE)
    discriminator = Discriminator(X_tr_s.shape[1], data['output_dim'], CGAN_CONFIG).to(DEVICE)
    
    optim_g = optim.Adam(generator.parameters(), lr=CGAN_CONFIG['lr_g'], betas=(0.5, 0.9))
    optim_d = optim.Adam(discriminator.parameters(), lr=CGAN_CONFIG['lr_d'], betas=(0.5, 0.9))
    
    scheduler_g = optim.lr_scheduler.ReduceLROnPlateau(optim_g, mode='min', factor=0.7, patience=15)

    print(f"Training WGAN-GP for {DATASET_NAME}...")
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

            # 1. Train Discriminator (Critic)
            for _ in range(CGAN_CONFIG['n_critic']):
                optim_d.zero_grad()
                z = torch.randn(batch_size, CGAN_CONFIG['noise_dim'], device=DEVICE)
                y_fake = generator(xb, z).detach()
                
                loss_d_real = discriminator(xb, yb).mean()
                loss_d_fake = discriminator(xb, y_fake).mean()
                
                gp = compute_gradient_penalty(discriminator, yb, y_fake, xb)
                loss_d = -loss_d_real + loss_d_fake + CGAN_CONFIG['lambda_gp'] * gp
                
                loss_d.backward()
                optim_d.step()

            # 2. Train Generator
            optim_g.zero_grad()
            z = torch.randn(batch_size, CGAN_CONFIG['noise_dim'], device=DEVICE)
            y_fake = generator(xb, z)
            
            loss_g_gan = -discriminator(xb, y_fake).mean()
            loss_g_mse = log_domain_mse_loss(y_fake, yb, scaler_y)
            loss_g_smooth = spectral_smoothness_penalty_from_scaled(y_fake, scaler_y, 0)
            
            loss_g = loss_g_gan + CGAN_CONFIG['lambda_mse'] * (loss_g_mse + CGAN_CONFIG['smoothness_lambda'] * loss_g_smooth)
            loss_g.backward()
            optim_g.step()

        generator.eval()
        with torch.no_grad():
            z_val = torch.randn(X_val_t.size(0), CGAN_CONFIG['noise_dim'], device=DEVICE)
            vyp = generator(X_val_t, z_val)
            val_mse = log_domain_mse_loss(vyp, y_val_t, scaler_y)
            val_smooth = spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 0)
            val_loss = (val_mse + CGAN_CONFIG['smoothness_lambda'] * val_smooth).item()

        scheduler_g.step(val_loss)
        
        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val - 1e-5:
            best_val, wait = val_loss, 0
            best_g_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
        else:
            wait += 1
            if wait >= CGAN_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_g_state:
        generator.load_state_dict(best_g_state)
        torch.save({'g_state_dict': best_g_state}, model_path)

    # Final Evaluation
    generator.eval()
    with torch.no_grad():
        z_te = torch.randn(X_te_s.shape[0], CGAN_CONFIG['noise_dim'], device=DEVICE)
        pred_te_s = generator(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE), z_te).cpu().numpy()
    
    evaluate_predictions(y_te_s, pred_te_s, scaler_y, f"WGAN-GP - {DATASET_NAME.upper()} Test")

if __name__ == '__main__':
    main()
