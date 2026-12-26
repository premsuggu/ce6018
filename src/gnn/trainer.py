"""
Training routines for the Seismic GNN.

Recipe shared with TabNet (see docs/comparison/protocol.md):
  Stage 1  data MSE (+ optional light physics), higher LR, early stopping
  Stage 2  data MSE + physics penalty, lower LR, early stopping on the same composite
Transfer (regional) learning: stage A trains only the readout heads, stage B unfreezes
everything with a smaller backbone LR; both are anchored to the source weights (L2-SP).
"""

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from .loss import AnchorLoss, DualMSELoss, PhysicsPINNLoss


class EarlyStopping:
    """Keeps the best state (lowest monitored value) and signals after `patience` bad epochs."""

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
        self.counter += 1
        return self.counter >= self.patience


def _std_targets(batch, ns, device):
    y = (batch.y_psa - ns['y_mean'].to(device)) / ns['y_std'].to(device)
    p = (batch.y_pga - ns['y_pga_mean'].to(device)) / ns['y_pga_std'].to(device)
    return y, p


def _data_loss(model, loader, ns, criterion, device) -> float:
    """Node-weighted mean data loss over a loader (no grad)."""
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            psa, pga = model(batch.x, batch.edge_index, batch.edge_attr)
            y, p = _std_targets(batch, ns, device)
            loss, _, _ = criterion(psa, y, pga, p)
            tot += loss.item() * batch.num_nodes
            n += batch.num_nodes
    return tot / max(n, 1)


def train_gnn(
    model: nn.Module,
    train_loader,
    val_loader,
    norm_stats: Dict[str, torch.Tensor],
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    alpha_psa: float = 1.0,
    alpha_pga: float = 1.0,
    physics_fn: Optional[PhysicsPINNLoss] = None,
    lambda_phys: float = 0.0,
    anchors: Optional[List[Tuple[AnchorLoss, float]]] = None,
    params: Optional[list] = None,
    verbose: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, List[float]], float, int]:
    """
    Generic training loop with ReduceLROnPlateau and early stopping.

    Objective per batch: data_MSE + lambda_phys * physics(model) + sum(w * anchor(model)).
    Early stopping monitors val_data_MSE + lambda_phys * physics(model).
    `params` may be a list of parameter groups (e.g. differential learning rates).
    Returns (history, best monitored value, last epoch). The best state is restored.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    use_phys = physics_fn is not None and lambda_phys > 0
    anchors = anchors or []

    optimizer = optim.Adam(params if params is not None else model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=max(3, patience // 3))
    stopper = EarlyStopping(patience=patience)
    criterion = DualMSELoss(alpha_psa=alpha_psa, alpha_pga=alpha_pga)
    history: Dict[str, List[float]] = {'train': [], 'train_data': [], 'val': [], 'val_data': [], 'phys': []}
    stopped = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        tot, tot_data, n = 0.0, 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            psa, pga = model(batch.x, batch.edge_index, batch.edge_attr)
            y, p = _std_targets(batch, norm_stats, device)
            data_loss, _, _ = criterion(psa, y, pga, p)
            loss = data_loss
            if use_phys:
                loss = loss + lambda_phys * physics_fn(model)
            for anchor_fn, w in anchors:
                loss = loss + w * anchor_fn(model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot += loss.item() * batch.num_nodes
            tot_data += data_loss.item() * batch.num_nodes
            n += batch.num_nodes

        val_data = _data_loss(model, val_loader, norm_stats, criterion, device)
        phys = 0.0
        if use_phys:                           # fixed probe grid -> deterministic monitor
            model.eval()
            physics_fn.eval()
            with torch.no_grad():
                phys = float(physics_fn(model))
            physics_fn.train()
        monitored = val_data + lambda_phys * phys
        scheduler.step(monitored)

        history['train'].append(tot / n)
        history['train_data'].append(tot_data / n)
        history['val'].append(monitored)
        history['val_data'].append(val_data)
        history['phys'].append(phys)
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"Epoch {epoch:4d} | train {tot / n:.4f} | val data {val_data:.4f} | phys {phys:.5f}")
        if stopper.step(monitored, model):
            stopped = epoch
            if verbose:
                print(f"Early stopping at epoch {epoch} (best monitored {stopper.best_val:.4f})")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    return history, stopper.best_val, stopped


def finetune_pinn(
    model: nn.Module,
    train_loader,
    norm_stats: Dict[str, torch.Tensor],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    alpha: float = 5.0,
    val_loader=None,
    patience: int = 15,
    periods: Optional[list] = None,
    verbose: bool = True,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Physics-informed fine-tuning (stage 2) on a copy of `model`.
    Uses the correct PSA *and* PGA target statistics for the physics probes.
    With a val_loader the best composite epoch is restored; without one the final
    epoch is returned (kept for backward compatibility).
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ft_model = copy.deepcopy(model).to(device)
    phys = PhysicsPINNLoss(norm_stats['y_mean'], norm_stats['y_std'], norm_stats['e_mean'],
                           norm_stats['y_pga_mean'], norm_stats['y_pga_std'], periods=periods).to(device)
    train_gnn(ft_model, train_loader, val_loader if val_loader is not None else train_loader, norm_stats,
              epochs=epochs, lr=lr, weight_decay=weight_decay,
              patience=patience if val_loader is not None else epochs + 1,
              physics_fn=phys, lambda_phys=alpha, verbose=verbose, device=device)
    return ft_model


BACKBONE = ['conv1', 'conv2', 'conv3', 'edge_nn1', 'edge_nn2', 'edge_nn3']
HEADS = ['readout_psa', 'readout_pga']


def train_gnn_transfer(
    source_model: nn.Module,
    train_loader,
    val_loader,
    norm_stats: Dict[str, torch.Tensor],
    physics_fn: Optional[PhysicsPINNLoss],
    lambda_phys: float = 1.0,
    head_epochs: int = 60,
    full_epochs: int = 60,
    head_lr: float = 1e-3,
    backbone_lr: float = 5e-5,
    full_head_lr: float = 2e-4,
    lambda_anchor_backbone: float = 1.0,
    lambda_anchor_head: float = 0.1,
    patience: int = 15,
    verbose: bool = False,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Two-stage regional transfer of a pre-trained GNN.
    `norm_stats` must be the SOURCE model's statistics (inputs, edges and targets), so the
    transferred model starts exactly at the source predictions.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = copy.deepcopy(source_model).to(device)
    anchor_bb = AnchorLoss(source_model, BACKBONE)
    anchor_hd = AnchorLoss(source_model, HEADS)

    # Stage A: heads only
    for name, p in model.named_parameters():
        p.requires_grad = any(h in name for h in HEADS)
    train_gnn(model, train_loader, val_loader, norm_stats, epochs=head_epochs, lr=head_lr,
              patience=patience, physics_fn=physics_fn, lambda_phys=lambda_phys,
              anchors=[(anchor_hd, lambda_anchor_head)],
              params=[p for p in model.parameters() if p.requires_grad], verbose=verbose, device=device)

    # Stage B: everything, small backbone LR, anchored
    for p in model.parameters():
        p.requires_grad = True
    groups = [{'params': [p for n, p in model.named_parameters() if any(b in n for b in BACKBONE)], 'lr': backbone_lr},
              {'params': [p for n, p in model.named_parameters() if not any(b in n for b in BACKBONE)], 'lr': full_head_lr}]
    train_gnn(model, train_loader, val_loader, norm_stats, epochs=full_epochs, lr=full_head_lr,
              patience=patience, physics_fn=physics_fn, lambda_phys=lambda_phys,
              anchors=[(anchor_bb, lambda_anchor_backbone), (anchor_hd, lambda_anchor_head)],
              params=groups, verbose=verbose, device=device)
    return model
