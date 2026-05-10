import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from data_loader import load_nga_data, get_train_val_test_split
from utils import (
    DEVICE, evaluate_predictions, log_domain_mse_loss, 
    spectral_smoothness_penalty_from_scaled
)

# -----------------------------
# Configuration
# -----------------------------
MODEL_SAVE_DIR = 'results/models/lstm'
LSTM_CONFIG = {
    'encoder_hidden_dims': [256, 128],
    'lstm_hidden_dim': 128,
    'lstm_layers': 1,
    'dropout': 0.1,
    'lr': 0.001,
    'batch_size': 128,
    'weight_decay': 1e-5,
    'smoothness_lambda': 0.05,
    'teacher_forcing_ratio': 0.5, # Only used during training
}
LSTM_MAX_EPOCHS = 200
LSTM_PATIENCE = 30

# --- Workflow Flags ---
FORCE_RETRAIN = False
CONTINUE_TRAINING = False

# -----------------------------
# Model Architecture
# -----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim, static_dim, seq_len, config):
        super(LSTMRegressor, self).__init__()
        self.seq_len = seq_len
        self.static_dim = static_dim # PGA, PGV
        
        # 1. Context Encoder
        encoder_layers = []
        curr_dim = input_dim
        for h in config['encoder_hidden_dims']:
            encoder_layers.append(nn.Linear(curr_dim, h))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(config['dropout']))
            curr_dim = h
        self.encoder = nn.Sequential(*layers if (layers := encoder_layers) else [nn.Identity()])
        self.context_dim = curr_dim
        
        # 2. Static Head (PGA, PGV)
        self.static_head = nn.Linear(self.context_dim, static_dim)
        
        # 3. LSTM Decoder
        # Input at each step: [prev_val, context]
        self.lstm = nn.LSTM(
            input_size=1 + self.context_dim, 
            hidden_size=config['lstm_hidden_dim'],
            num_layers=config['lstm_layers'],
            batch_first=True,
            dropout=config['dropout'] if config['lstm_layers'] > 1 else 0
        )
        self.out_projection = nn.Linear(config['lstm_hidden_dim'], 1)

    def forward(self, x, y_gt=None, teacher_forcing_ratio=0.0):
        batch_size = x.size(0)
        
        # Encode static context
        context = self.encoder(x) # [batch, context_dim]
        
        # Predict Static Targets
        static_out = self.static_head(context) # [batch, static_dim]
        
        # Initialize LSTM hidden state with context (repeated for layers)
        # We'll use a simple approach: zeros for h and c, context is part of input
        h = torch.zeros(self.lstm.num_layers, batch_size, self.lstm.hidden_size).to(x.device)
        c = torch.zeros(self.lstm.num_layers, batch_size, self.lstm.hidden_size).to(x.device)
        
        # Start sequence with PGA (index 0 of static_out)
        # Our PSA sequence prediction
        seq_outputs = []
        
        # Initial input: [PGA_pred, context]
        current_val = static_out[:, 0:1] 
        
        for t in range(self.seq_len):
            # Input combine: [batch, 1 + context_dim]
            lstm_input = torch.cat([current_val, context], dim=1).unsqueeze(1) # [batch, 1, 1+context_dim]
            
            out, (h, c) = self.lstm(lstm_input, (h, c))
            pred = self.out_projection(out.squeeze(1)) # [batch, 1]
            seq_outputs.append(pred)
            
            # Teacher forcing logic
            if y_gt is not None and random.random() < teacher_forcing_ratio:
                # y_gt shape is [batch, static_dim + seq_len]
                # we need the gt for PSA step t, which is at index static_dim + t
                current_val = y_gt[:, self.static_dim + t].unsqueeze(1)
            else:
                current_val = pred
        
        seq_out = torch.cat(seq_outputs, dim=1) # [batch, seq_len]
        
        # Concatenate back to original order: [PGA, PGV, PSA...]
        return torch.cat([static_out, seq_out], dim=1)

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
    # NGA has PGA and PGV as first two outputs
    static_targets = ['log10_PGA', 'log10_PGV']
    seq_targets = [f'log10_{p}' for p in nga_period_cols]
    output_cols = static_targets + seq_targets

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

    train_loader = DataLoader(TensorDataset(torch.Tensor(X_tr_s), torch.Tensor(y_tr_s)), batch_size=LSTM_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.Tensor(X_val_s), torch.Tensor(y_val_s)), batch_size=LSTM_CONFIG['batch_size'])

    model_path = os.path.join(MODEL_SAVE_DIR, 'lstm_model.pt')
    model = LSTMRegressor(len(input_cols), len(static_targets), len(seq_targets), LSTM_CONFIG).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=LSTM_CONFIG['lr'], weight_decay=LSTM_CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.6, patience=10)

    should_train = True
    if os.path.exists(model_path) and not FORCE_RETRAIN:
        print(f"Loading existing LSTM model: {model_path}")
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        if not CONTINUE_TRAINING:
            print("Evaluation only (set CONTINUE_TRAINING=True to train further).")
            should_train = False

    if should_train:
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(LSTM_MAX_EPOCHS):
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                optimizer.zero_grad()
                
                # Forward with teacher forcing
                outputs = model(batch_X, y_gt=batch_y, teacher_forcing_ratio=LSTM_CONFIG['teacher_forcing_ratio'])
                
                mse_loss = log_domain_mse_loss(outputs, batch_y, scaler_y)
                smooth_loss = spectral_smoothness_penalty_from_scaled(outputs, scaler_y, sa_start_idx=len(static_targets))
                total_loss = mse_loss + LSTM_CONFIG['smoothness_lambda'] * smooth_loss
                
                total_loss.backward()
                optimizer.step()
                train_loss += total_loss.item()
            
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                    # Inference uses autoregressive mode (teacher_forcing_ratio=0)
                    outputs = model(batch_X)
                    v_mse = log_domain_mse_loss(outputs, batch_y, scaler_y)
                    val_loss += v_mse.item()
            
            avg_train = train_loss / len(train_loader)
            avg_val = val_loss / len(val_loader)
            scheduler.step(avg_val)
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{LSTM_MAX_EPOCHS} | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}")
            
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                torch.save({'model_state_dict': model.state_dict()}, model_path)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= LSTM_PATIENCE:
                    print("Early stopping triggered.")
                    break

    # Final Evaluation
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        y_te_pred = model(torch.Tensor(X_te_s).to(DEVICE)).cpu().numpy()
    
    evaluate_predictions(y_te_s, y_te_pred, scaler_y, "LSTM - NGA Test")

if __name__ == "__main__":
    main()
