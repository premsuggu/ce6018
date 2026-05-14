import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from data_loader import load_nga_data, get_train_val_test_split
from utils import (
    DEVICE, evaluate_predictions, spectral_smoothness_penalty_from_scaled
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/gan'
GAN_CONFIG = {
    'noise_dim': 32,
    'g_hidden_dims': [256, 512, 512],
    'd_hidden_dims': [512, 256],
    'lr_g': 0.0002,
    'lr_d': 0.0001,
    'batch_size': 128,
    'dropout': 0.3,
    'smoothness_lambda': 0.01, # Keep spectra physically plausible
}
GAN_MAX_EPOCHS = 200
GAN_PATIENCE = 50

# --- Workflow Flags ---
FORCE_RETRAIN = False
CONTINUE_TRAINING = True

# -----------------------------
# Model Architectures
# -----------------------------

class Generator(nn.Module):
    def __init__(self, x_dim, noise_dim, y_dim, hidden_dims):
        super(Generator, self).__init__()
        layers = []
        curr_dim = x_dim + noise_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LeakyReLU(0.2))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, y_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, z):
        return self.net(torch.cat([x, z], dim=1))

class Discriminator(nn.Module):
    def __init__(self, x_dim, y_dim, hidden_dims, dropout=0.3):
        super(Discriminator, self).__init__()
        layers = []
        curr_dim = x_dim + y_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(dropout))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=1))

# -----------------------------
# Main Script
# -----------------------------

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Load NGA data
    nga_clean, nga_period_cols = load_nga_data()

    input_cols = [
        'Earthquake Magnitude', 'Joyner-Boore Dist. (km)',
        'Mechanism Based on Rake Angle', 'NEHRP_Class_Encoded',
        'log10_Vs30_proxy', 'log10_Rjb',
    ]
    output_cols = ['log10_PGA', 'log10_PGV'] + [f'log10_{p}' for p in nga_period_cols]

    X = nga_clean[input_cols].values
    y = nga_clean[output_cols].values
    
    X_tr, X_val, X_te, y_tr, y_val, y_te, _, _, _ = get_train_val_test_split(X, y)

    scaler_X, scaler_y = StandardScaler(), StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_tr)
    y_tr_s = scaler_y.fit_transform(y_tr)
    X_val_s = scaler_X.transform(X_val)
    y_val_s = scaler_y.transform(y_val)
    X_te_s = scaler_X.transform(X_te)
    y_te_s = scaler_y.transform(y_te)

    train_loader = DataLoader(TensorDataset(torch.Tensor(X_tr_s), torch.Tensor(y_tr_s)), batch_size=GAN_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.Tensor(X_val_s), torch.Tensor(y_val_s)), batch_size=GAN_CONFIG['batch_size'])

    netG = Generator(len(input_cols), GAN_CONFIG['noise_dim'], len(output_cols), GAN_CONFIG['g_hidden_dims']).to(DEVICE)
    netD = Discriminator(len(input_cols), len(output_cols), GAN_CONFIG['d_hidden_dims'], GAN_CONFIG['dropout']).to(DEVICE)
    
    criterion = nn.BCELoss()
    optimizerG = optim.Adam(netG.parameters(), lr=GAN_CONFIG['lr_g'], betas=(0.5, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=GAN_CONFIG['lr_d'], betas=(0.5, 0.999))

    model_path = os.path.join(MODEL_SAVE_DIR, 'gan_model.pt')
    
    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        print(f"Loading existing GAN model: {model_path}")
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        netG.load_state_dict(checkpoint['netG_state_dict'])
        netD.load_state_dict(checkpoint['netD_state_dict'])
        if not CONTINUE_TRAINING:
            print("Evaluation only (set CONTINUE_TRAINING=True to train further).")
            should_train = False

    if should_train:
        for epoch in range(GAN_MAX_EPOCHS):
            netG.train()
            netD.train()
            
            total_d_loss = 0
            total_g_loss = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                batch_size = batch_X.size(0)
                
                # 1. Update Discriminator: max log(D(x)) + log(1 - D(G(z)))
                optimizerD.zero_grad()
                
                # Real
                label_real = torch.ones(batch_size, 1).to(DEVICE)
                output_real = netD(batch_X, batch_y)
                loss_d_real = criterion(output_real, label_real)
                
                # Fake
                noise = torch.randn(batch_size, GAN_CONFIG['noise_dim']).to(DEVICE)
                fake_y = netG(batch_X, noise)
                label_fake = torch.zeros(batch_size, 1).to(DEVICE)
                output_fake = netD(batch_X, fake_y.detach())
                loss_d_fake = criterion(output_fake, label_fake)
                
                loss_d = loss_d_real + loss_d_fake
                loss_d.backward()
                optimizerD.step()
                total_d_loss += loss_d.item()
                
                # 2. Update Generator: max log(D(G(z)))
                optimizerG.zero_grad()
                label_g = torch.ones(batch_size, 1).to(DEVICE)
                output_g = netD(batch_X, fake_y)
                loss_g_adv = criterion(output_g, label_g)
                
                # Add smoothness penalty
                loss_smooth = spectral_smoothness_penalty_from_scaled(fake_y, scaler_y, sa_start_idx=2)
                loss_g = loss_g_adv + GAN_CONFIG['smoothness_lambda'] * loss_smooth
                
                loss_g.backward()
                optimizerG.step()
                total_g_loss += loss_g.item()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{GAN_MAX_EPOCHS} | D Loss: {total_d_loss/len(train_loader):.4f} | G Loss: {total_g_loss/len(train_loader):.4f}")

            if (epoch + 1) % 20 == 0 or epoch == 0:
                torch.save({
                    'netG_state_dict': netG.state_dict(),
                    'netD_state_dict': netD.state_dict(),
                }, model_path)

    # Final Evaluation
    netG.eval()
    with torch.no_grad():
        noise = torch.randn(X_te_s.shape[0], GAN_CONFIG['noise_dim']).to(DEVICE)
        y_te_pred = netG(torch.Tensor(X_te_s).to(DEVICE), noise).cpu().numpy()
    
    evaluate_predictions(y_te_s, y_te_pred, scaler_y, "GAN - NGA Test")

if __name__ == "__main__":
    main()
