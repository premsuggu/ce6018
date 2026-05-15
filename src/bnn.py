import os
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
MODEL_SAVE_DIR = 'results/models/bnn'
BNN_CONFIG = {
	'hidden_dims': [512, 512, 256, 128],
	'dropout': 0.2,
	'lr': 0.0008,
	'batch_size': 128,
	'weight_decay': 2e-5,
	'smoothness_lambda': 0.02,
	'mc_samples': 50,
}
BNN_MAX_EPOCHS = 1
BNN_PATIENCE = 30

# --- Workflow Flags ---
FORCE_RETRAIN = False
CONTINUE_TRAINING = False

# -----------------------------
# Model Architecture (MC Dropout)
# -----------------------------

class BNNRegressor(nn.Module):
	def __init__(self, input_dim, output_dim, hidden_dims, dropout=0.2):
		super(BNNRegressor, self).__init__()
		layers = []
		curr_dim = input_dim
		for h in hidden_dims:
			layers.append(nn.Linear(curr_dim, h))
			layers.append(nn.ReLU())
			layers.append(nn.Dropout(dropout))
			curr_dim = h
		layers.append(nn.Linear(curr_dim, output_dim))
		self.network = nn.Sequential(*layers)

	def forward(self, x):
		return self.network(x)

def mc_dropout_predict(model, x_t, mc_samples):
	"""Runs multiple stochastic forward passes to approximate predictive mean/variance."""
	model.train()  # Enable dropout at inference time.
	preds = []
	with torch.no_grad():
		for _ in range(mc_samples):
			preds.append(model(x_t).unsqueeze(0))
	pred_stack = torch.cat(preds, dim=0)
	mean = pred_stack.mean(dim=0)
	var = pred_stack.var(dim=0, unbiased=False)
	return mean, var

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

	# Fit scalers
	scaler_X, scaler_y = StandardScaler(), StandardScaler()
	X_tr_s = scaler_X.fit_transform(X_tr)
	y_tr_s = scaler_y.fit_transform(y_tr)

	X_val_s = scaler_X.transform(X_val)
	y_val_s = scaler_y.transform(y_val)
	X_te_s = scaler_X.transform(X_te)
	y_te_s = scaler_y.transform(y_te)

	model_path = os.path.join(MODEL_SAVE_DIR, 'bnn_model.pt')
	model = BNNRegressor(len(input_cols), len(output_cols), BNN_CONFIG['hidden_dims'], BNN_CONFIG['dropout']).to(DEVICE)

	optimizer = optim.AdamW(model.parameters(), lr=BNN_CONFIG['lr'], weight_decay=BNN_CONFIG['weight_decay'])
	scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.6, patience=10)

	should_train = True
	if os.path.exists(model_path) and not FORCE_RETRAIN:
		print(f"Loading existing BNN model: {model_path}")
		checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
		model.load_state_dict(checkpoint['model_state_dict'])
		if not CONTINUE_TRAINING:
			print("Evaluation only (set CONTINUE_TRAINING=True to train further).")
			should_train = False
		else:
			optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
			print(f"Continuing training for {BNN_MAX_EPOCHS} epochs...")

	if should_train:
		print(f"Training BNN model with {len(output_cols)} targets...")
		ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
		dl = DataLoader(ds, batch_size=BNN_CONFIG['batch_size'], shuffle=True)

		X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=DEVICE)
		y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=DEVICE)

		best_val, wait = float('inf'), 0
		best_state = None

		for epoch in range(BNN_MAX_EPOCHS):
			model.train()
			for xb, yb in dl:
				xb, yb = xb.to(DEVICE), yb.to(DEVICE)
				optimizer.zero_grad()
				yp = model(xb)

				loss = log_domain_mse_loss(yp, yb, scaler_y) + \
					   BNN_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(yp, scaler_y, 2)

				loss.backward()
				optimizer.step()

			model.eval()
			with torch.no_grad():
				vyp = model(X_val_t)
				val_loss = log_domain_mse_loss(vyp, y_val_t, scaler_y) + \
						   BNN_CONFIG['smoothness_lambda'] * spectral_smoothness_penalty_from_scaled(vyp, scaler_y, 2)
				val_loss = val_loss.item()

			scheduler.step(val_loss)

			if epoch == 0 or (epoch + 1) % 20 == 0:
				print(f"Epoch {epoch+1:03d} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

			if val_loss < best_val - 1e-4:
				best_val, wait = val_loss, 0
				best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
			else:
				wait += 1
				if wait >= BNN_PATIENCE:
					print(f"Early stopping at epoch {epoch+1}")
					break

		if best_state:
			model.load_state_dict(best_state)
			torch.save({
				'model_state_dict': best_state,
				'optimizer_state_dict': optimizer.state_dict(),
			}, model_path)
			print(f"Model saved to {model_path}")

	# Final Evaluation (deterministic forward)
	model.eval()
	with torch.no_grad():
		pred_te_s = model(torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()

	evaluate_predictions(y_te_s, pred_te_s, scaler_y, "BNN (MC Dropout) Test Evaluation")

	# Optional: MC Dropout uncertainty on test set
	x_te_t = torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)
	pred_mean_s, pred_var_s = mc_dropout_predict(model, x_te_t, BNN_CONFIG['mc_samples'])
	print(f"MC Dropout | mean std (scaled): {float(torch.sqrt(pred_var_s).mean().cpu()):.6f}")

if __name__ == '__main__':
	main()
