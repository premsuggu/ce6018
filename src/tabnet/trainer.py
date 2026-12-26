"""
Training loops for TabNet's internal PyTorch network.

Recipe shared with the GNN (docs/comparison/protocol.md):
  Stage 1  data MSE (+ optional light physics), higher LR, early stopping
  Stage 2  data MSE + physics penalty, lower LR, early stopping on the same composite
Transfer learning: stage A trains only the output mapping, stage B fine-tunes all
weights with a small LR; both are anchored (L2-SP) to the source weights.
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor
from torch.utils.data import DataLoader, TensorDataset

from ..common.features import period_seconds
from .dataset import TabNetDataBundle
from .loss import SpectralSmoothnessLoss, TabNetPhysicsLoss


class EarlyStopping:
    """Monitors a validation value and keeps the best network state."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.wait = 0
        self.best_state = None
        self.early_stop = False

    def __call__(self, val_loss: float, model_network: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
            self.best_state = {k: v.detach().clone() for k, v in model_network.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.early_stop = True
        return self.early_stop

    def restore(self, model_network: nn.Module):
        if self.best_state is not None:
            model_network.load_state_dict(self.best_state)


class ParamAnchor(nn.Module):
    """L2-SP anchor: mean squared distance of (selected) network parameters from a reference state."""

    def __init__(self, network: nn.Module, prefixes: Optional[List[str]] = None):
        super().__init__()
        self.ref = {n: p.detach().clone() for n, p in network.named_parameters()
                    if prefixes is None or any(n.startswith(pf) for pf in prefixes)}

    def forward(self, network: nn.Module) -> torch.Tensor:
        loss, n = None, 0
        for name, p in network.named_parameters():
            if name in self.ref:
                term = torch.sum((p - self.ref[name].to(p.device)) ** 2)
                loss = term if loss is None else loss + term
                n += p.numel()
        return loss / max(n, 1) if loss is not None else torch.zeros(())


def _run_stage(
    network: nn.Module,
    bundle: TabNetDataBundle,
    stage: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    patience: int,
    physics_loss_fn: Optional[TabNetPhysicsLoss],
    lambda_phys: float,
    smoothness_fn: Optional[SpectralSmoothnessLoss],
    lambda_smooth: float,
    anchors: Optional[List[Tuple[ParamAnchor, float]]],
    param_groups: Optional[list],
    device: str,
    verbose: bool,
    epoch_offset: int = 0,
) -> List[dict]:
    """One training stage with AdamW, ReduceLROnPlateau, grad clipping and early stopping."""
    loader = DataLoader(TensorDataset(torch.tensor(bundle.X_train), torch.tensor(bundle.y_train)),
                        batch_size=batch_size, shuffle=True)
    X_val = torch.tensor(bundle.X_val, device=device)
    y_val = torch.tensor(bundle.y_val, device=device)
    use_phys = physics_loss_fn is not None and lambda_phys > 0
    use_smooth = smoothness_fn is not None and lambda_smooth > 0
    anchors = anchors or []

    opt = torch.optim.AdamW(param_groups if param_groups is not None else network.parameters(),
                            lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.6,
                                                       patience=max(3, patience // 3), min_lr=1e-6)
    stopper = EarlyStopping(patience=patience, min_delta=1e-4)
    records = []

    for ep in range(1, epochs + 1):
        network.train()
        sums = np.zeros(4)  # data, smooth, phys, total
        nb = 0
        for xb, yb in loader:
            if xb.size(0) < 2:
                continue
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            yp = network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp
            data = torch.mean((yp - yb) ** 2)
            smooth = smoothness_fn(yp, is_scaled=True) if use_smooth else torch.zeros((), device=device)
            phys = physics_loss_fn(network)[0] if use_phys else torch.zeros((), device=device)
            loss = data + lambda_smooth * smooth + lambda_phys * phys
            for anchor, w in anchors:
                loss = loss + w * anchor(network)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=2.0)
            opt.step()
            sums += [data.item(), smooth.item(), phys.item(), loss.item()]
            nb += 1
        sums /= max(nb, 1)

        network.eval()
        with torch.no_grad():
            vyp = network(X_val)
            vyp = vyp[0] if isinstance(vyp, tuple) else vyp
            v_data = float(torch.mean((vyp - y_val) ** 2))
            v_smooth = float(smoothness_fn(vyp, is_scaled=True)) if use_smooth else 0.0
            if use_phys:                       # fixed probe grid -> deterministic monitor
                physics_loss_fn.eval()
                v_phys = float(physics_loss_fn(network)[0])
                physics_loss_fn.train()
            else:
                v_phys = 0.0
        v_total = v_data + lambda_smooth * v_smooth + lambda_phys * v_phys
        lr_now = opt.param_groups[0]['lr']
        sched.step(v_total)

        records.append({'epoch': epoch_offset + ep, 'stage': stage,
                        'train_data_loss': sums[0], 'train_smooth_loss': sums[1],
                        'train_phys_loss': sums[2], 'train_total_loss': sums[3],
                        'val_data_loss': v_data, 'val_smooth_loss': v_smooth,
                        'val_phys_loss': v_phys, 'val_total_loss': v_total, 'lr': lr_now})
        if verbose and (ep == 1 or ep % 10 == 0):
            print(f"[Stage {stage}] Epoch {ep:03d} | train {sums[3]:.4f} | val data {v_data:.4f} "
                  f"| phys {v_phys:.5f} | lr {lr_now:.1e}")
        if stopper(v_total, network):
            if verbose:
                print(f"[Stage {stage}] early stop at epoch {ep}")
            break
    stopper.restore(network)
    return records


def _smoothness(bundle: TabNetDataBundle, device: str) -> SpectralSmoothnessLoss:
    stats = bundle.get_scaler_stats()
    return SpectralSmoothnessLoss(stats['y_mean'], stats['y_std'], sa_start_idx=1,
                                  periods_s=period_seconds(bundle.periods)).to(device)


def train_tabnet_with_physics(
    model: TabNetRegressor,
    bundle: TabNetDataBundle,
    physics_loss_fn: Optional[TabNetPhysicsLoss] = None,
    lambda_phys: float = 0.20,
    lambda_smooth: float = 0.0,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[TabNetRegressor, pd.DataFrame]:
    """Single-stage training: data MSE (+ smoothness) + lambda_phys * physics."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.network.to(device)
    if physics_loss_fn is not None:
        physics_loss_fn.to(device)
    recs = _run_stage(model.network, bundle, 1, epochs, lr, weight_decay, batch_size, patience,
                      physics_loss_fn, lambda_phys, _smoothness(bundle, device), lambda_smooth,
                      None, None, device, verbose)
    return model, pd.DataFrame(recs).drop(columns='stage')


def train_tabnet_staged(
    model: TabNetRegressor,
    bundle: TabNetDataBundle,
    physics_loss_fn: Optional[TabNetPhysicsLoss] = None,
    stage1_epochs: int = 50,
    stage2_epochs: int = 40,
    batch_size: int = 256,
    stage1_lr: float = 3e-3,
    stage2_lr: float = 5e-4,
    lambda_smooth: float = 0.0,
    lambda_phys: float = 2.0,
    stage1_lambda_phys: float = 0.0,
    patience: int = 15,
    weight_decay: float = 1e-4,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[TabNetRegressor, pd.DataFrame]:
    """
    Stage 1: data (+ stage1_lambda_phys * physics). Stage 2: data + lambda_phys * physics at a
    lower LR. Each stage restores its best validation-composite state.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.network.to(device)
    if physics_loss_fn is not None:
        physics_loss_fn.to(device)
    smooth = _smoothness(bundle, device)
    recs = _run_stage(model.network, bundle, 1, stage1_epochs, stage1_lr, weight_decay, batch_size, patience,
                      physics_loss_fn, stage1_lambda_phys, smooth, lambda_smooth, None, None, device, verbose)
    if physics_loss_fn is not None and stage2_epochs > 0:
        recs += _run_stage(model.network, bundle, 2, stage2_epochs, stage2_lr, weight_decay, batch_size,
                           patience, physics_loss_fn, lambda_phys, smooth, lambda_smooth, None, None,
                           device, verbose, epoch_offset=len(recs))
    return model, pd.DataFrame(recs)


def train_tabnet_transfer(
    model: TabNetRegressor,
    bundle: TabNetDataBundle,
    physics_loss_fn: Optional[TabNetPhysicsLoss],
    lambda_phys: float = 1.0,
    head_epochs: int = 60,
    full_epochs: int = 60,
    head_lr: float = 2e-3,
    full_lr: float = 2e-4,
    lambda_anchor: float = 1.0,
    batch_size: int = 64,
    patience: int = 15,
    weight_decay: float = 1e-5,
    device: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[TabNetRegressor, pd.DataFrame]:
    """
    Regional transfer of a pre-trained TabNet (model must already hold source weights and
    `bundle` must be built with the source scalers).
      Stage A: only `tabnet.final_mapping` (the output layer) is trained.
      Stage B: all weights, small LR, L2-SP anchor to the source weights.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    net = model.network.to(device)
    if physics_loss_fn is not None:
        physics_loss_fn.to(device)
    anchor = ParamAnchor(net)

    head = [p for n, p in net.named_parameters() if 'final_mapping' in n]
    for n, p in net.named_parameters():
        p.requires_grad = 'final_mapping' in n
    recs = _run_stage(net, bundle, 1, head_epochs, head_lr, weight_decay, batch_size, patience,
                      physics_loss_fn, lambda_phys, None, 0.0, None, head, device, verbose)
    for p in net.parameters():
        p.requires_grad = True
    recs += _run_stage(net, bundle, 2, full_epochs, full_lr, weight_decay, batch_size, patience,
                       physics_loss_fn, lambda_phys, None, 0.0, [(anchor, lambda_anchor)], None,
                       device, verbose, epoch_offset=len(recs))
    return model, pd.DataFrame(recs)
