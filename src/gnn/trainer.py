"""
Training engine, early stopping, and physics-informed fine-tuning for Seismic GNN.
Reference: Cell 5 & Cell 11 of others/gnn/GNN.ipynb.
"""

import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader

from .loss import DualMSELoss, PhysicsPINNLoss


class EarlyStopping:
    """
    Early stopping helper tracking validation loss with patience and checkpointing.
    """

    def __init__(self, patience: int = 15, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best_val = float('inf')
        self.counter = 0
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_val - self.min_delta:
            self.best_val = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def train_gnn(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    norm_stats: Dict[str, torch.Tensor],
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    alpha_psa: float = 1.0,
    alpha_pga: float = 1.0,
    verbose: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, List[float]], float, int]:
    """
    Standard dual-headed training loop with ReduceLROnPlateau scheduler and Early Stopping.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    y_mean = norm_stats['y_mean'].to(device)
    y_std = norm_stats['y_std'].to(device)
    y_pga_mean = norm_stats['y_pga_mean'].to(device)
    y_pga_std = norm_stats['y_pga_std'].to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    early_stopping = EarlyStopping(patience=patience)
    criterion = DualMSELoss(alpha_psa=alpha_psa, alpha_pga=alpha_pga)

    history: Dict[str, List[float]] = {'train': [], 'train_psa': [], 'train_pga': [], 'val': []}

    total_train_nodes = sum(d.num_nodes for d in train_loader.dataset)
    total_val_nodes = sum(d.num_nodes for d in val_loader.dataset)
    stopped_at_epoch = epochs

    if verbose:
        print(f"{'Epoch':>6} | {'Train MSE':>10} | {'Val MSE':>10}")
        print("-" * 33)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_accum = 0.0
        train_loss_psa_accum = 0.0
        train_loss_pga_accum = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            psa_pred, pga_pred = model(batch.x, batch.edge_index, batch.edge_attr)

            # Standardize targets
            y_scaled = ((batch.y_psa - y_mean) / y_std).float()
            pga_scaled = ((batch.y_pga - y_pga_mean) / y_pga_std).float()

            loss, loss_psa, loss_pga = criterion(psa_pred, y_scaled, pga_pred, pga_scaled)
            loss.backward()
            optimizer.step()

            train_loss_accum += loss.item() * batch.num_nodes
            train_loss_psa_accum += loss_psa.item() * batch.num_nodes
            train_loss_pga_accum += loss_pga.item() * batch.num_nodes

        epoch_train_loss = train_loss_accum / total_train_nodes
        epoch_train_psa = train_loss_psa_accum / total_train_nodes
        epoch_train_pga = train_loss_pga_accum / total_train_nodes

        # Validation pass
        model.eval()
        val_loss_accum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                psa_pred, pga_pred = model(batch.x, batch.edge_index, batch.edge_attr)

                y_scaled = ((batch.y_psa - y_mean) / y_std).float()
                pga_scaled = ((batch.y_pga - y_pga_mean) / y_pga_std).float()

                loss, _, _ = criterion(psa_pred, y_scaled, pga_pred, pga_scaled)
                val_loss_accum += loss.item() * batch.num_nodes

        epoch_val_loss = val_loss_accum / total_val_nodes
        scheduler.step(epoch_val_loss)

        history['train'].append(epoch_train_loss)
        history['train_psa'].append(epoch_train_psa)
        history['train_pga'].append(epoch_train_pga)
        history['val'].append(epoch_val_loss)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"{epoch:>6} | {epoch_train_loss:>10.6f} | {epoch_val_loss:>10.6f}")

        if early_stopping.step(epoch_val_loss, model):
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}")
            stopped_at_epoch = epoch
            break

    if early_stopping.best_state is not None:
        model.load_state_dict(early_stopping.best_state)

    return history, early_stopping.best_val, stopped_at_epoch


def finetune_pinn(
    model: nn.Module,
    train_loader: DataLoader,
    norm_stats: Dict[str, torch.Tensor],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    alpha: float = 5.0,
    verbose: bool = True,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Physics-informed fine-tuning loop enforcing soil amplification and fault mechanism ordering.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ft_model = copy.deepcopy(model).to(device)
    ft_optimizer = optim.Adam(ft_model.parameters(), lr=lr, weight_decay=weight_decay)

    y_mean = norm_stats['y_mean'].to(device)
    y_std = norm_stats['y_std'].to(device)
    y_pga_mean = norm_stats['y_pga_mean'].to(device)
    y_pga_std = norm_stats['y_pga_std'].to(device)
    e_mean = norm_stats['e_mean'].to(device)

    data_criterion = DualMSELoss(alpha_psa=1.0, alpha_pga=1.0)
    pinn_criterion = PhysicsPINNLoss(y_mean=y_mean, y_std=y_std, e_mean=e_mean).to(device)

    ft_model.train()
    for ep in range(epochs):
        total_data = 0.0
        total_phys = 0.0
        n_b = len(train_loader)

        for batch in train_loader:
            batch = batch.to(device)
            ft_optimizer.zero_grad()

            psa_pred, pga_pred = ft_model(batch.x, batch.edge_index, batch.edge_attr)

            y_scaled = ((batch.y_psa - y_mean) / y_std).float()
            pga_scaled = ((batch.y_pga - y_pga_mean) / y_pga_std).float()

            loss_data, _, _ = data_criterion(psa_pred, y_scaled, pga_pred, pga_scaled)
            loss_phys = pinn_criterion(ft_model)

            loss = loss_data + (alpha * loss_phys)
            loss.backward()
            ft_optimizer.step()

            total_data += loss_data.item()
            total_phys += loss_phys.item()

        if verbose and ((ep + 1) % 5 == 0 or ep == 0):
            print(f"FT Epoch {ep+1:02d}/{epochs} | Data MSE: {total_data/n_b:.4f} | Phys Penalty: {total_phys/n_b:.4f}")

    return ft_model
