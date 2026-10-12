"""
Custom PyTorch training loops for TabNet with physics-informed regularization
and 2-stage training architecture (Supervised Pretraining -> PINN Calibration).
Tracks learning rate schedules, validation loss, and early stopping.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_tabnet.tab_model import TabNetRegressor
from torch.utils.data import DataLoader, TensorDataset

from .dataset import TabNetDataBundle
from .loss import LogDomainMSELoss, SpectralSmoothnessLoss, TabNetPhysicsLoss


class EarlyStopping:
    """Monitors validation loss and preserves the optimal state dictionary."""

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


def train_tabnet_with_physics(
    model: TabNetRegressor,
    bundle: TabNetDataBundle,
    physics_loss_fn: Optional[TabNetPhysicsLoss] = None,
    lambda_phys: float = 0.20,
    lambda_smooth: float = 0.02,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[TabNetRegressor, pd.DataFrame]:
    """
    Executes single-stage physics-informed training on TabNet's internal PyTorch network.
    Maintained for direct single-phase training and backward test compatibility.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.network.to(device)
    if physics_loss_fn is not None:
        physics_loss_fn.to(device)

    stats = bundle.get_scaler_stats()
    smoothness_fn = SpectralSmoothnessLoss(
        scaler_y_mean=stats['y_mean'],
        scaler_y_std=stats['y_std'],
        sa_start_idx=1,
    ).to(device)

    train_ds = TensorDataset(
        torch.tensor(bundle.X_train, dtype=torch.float32),
        torch.tensor(bundle.y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(bundle.X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(bundle.y_val, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.network.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.6, patience=6, min_lr=1e-6
    )
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-4)

    history_records = []

    for epoch in range(1, epochs + 1):
        model.network.train()
        train_data_loss = 0.0
        train_smooth_loss = 0.0
        train_phys_loss = 0.0
        train_total_loss = 0.0
        num_batches = 0

        for xb, yb in train_loader:
            if xb.size(0) < 2:
                continue
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()

            yp = model.network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp

            batch_data_loss = torch.mean((yp - yb) ** 2)
            batch_smooth_loss = smoothness_fn(yp, is_scaled=True)

            batch_loss = batch_data_loss + lambda_smooth * batch_smooth_loss

            if physics_loss_fn is not None and lambda_phys > 0:
                batch_phys_loss, _ = physics_loss_fn(model.network)
                batch_loss = batch_loss + lambda_phys * batch_phys_loss
            else:
                batch_phys_loss = torch.tensor(0.0, device=device)

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), max_norm=2.0)
            optimizer.step()

            train_data_loss += float(batch_data_loss.item())
            train_smooth_loss += float(batch_smooth_loss.item())
            train_phys_loss += float(batch_phys_loss.item())
            train_total_loss += float(batch_loss.item())
            num_batches += 1

        train_data_loss /= max(1, num_batches)
        train_smooth_loss /= max(1, num_batches)
        train_phys_loss /= max(1, num_batches)
        train_total_loss /= max(1, num_batches)

        # Validation step
        model.network.eval()
        with torch.no_grad():
            vyp = model.network(X_val_t)
            vyp = vyp[0] if isinstance(vyp, tuple) else vyp
            val_data_loss = float(torch.mean((vyp - y_val_t) ** 2).item())
            val_smooth_loss = float(smoothness_fn(vyp, is_scaled=True).item())

            val_total_loss = val_data_loss + lambda_smooth * val_smooth_loss
            if physics_loss_fn is not None and lambda_phys > 0:
                val_phys_loss_t, _ = physics_loss_fn(model.network)
                val_phys_loss = float(val_phys_loss_t.item())
                val_total_loss = val_total_loss + lambda_phys * val_phys_loss
            else:
                val_phys_loss = 0.0

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_total_loss)

        record = {
            'epoch': epoch,
            'train_data_loss': train_data_loss,
            'train_smooth_loss': train_smooth_loss,
            'train_phys_loss': train_phys_loss,
            'train_total_loss': train_total_loss,
            'val_data_loss': val_data_loss,
            'val_smooth_loss': val_smooth_loss,
            'val_phys_loss': val_phys_loss,
            'val_total_loss': val_total_loss,
            'lr': current_lr,
        }
        history_records.append(record)

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:03d} | "
                f"Train: {train_total_loss:.4f} (Data: {train_data_loss:.4f}, Phys: {train_phys_loss:.4f}) | "
                f"Val: {val_total_loss:.4f} (Data: {val_data_loss:.4f}, Phys: {val_phys_loss:.4f}) | "
                f"LR: {current_lr:.2e}"
            )

        if early_stopping(val_total_loss, model.network):
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}. Restoring best model state.")
            break

    early_stopping.restore(model.network)
    history_df = pd.DataFrame(history_records)
    return model, history_df


def train_tabnet_staged(
    model: TabNetRegressor,
    bundle: TabNetDataBundle,
    physics_loss_fn: Optional[TabNetPhysicsLoss] = None,
    stage1_epochs: int = 50,
    stage2_epochs: int = 40,
    batch_size: int = 256,
    stage1_lr: float = 3e-3,
    stage2_lr: float = 5e-4,
    lambda_smooth: float = 0.02,
    lambda_phys: float = 2.0,
    stage1_lambda_phys: float = 1.0,
    patience: int = 15,
    weight_decay: float = 1e-4,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[TabNetRegressor, pd.DataFrame]:
    """
    Executes a 2-stage training regimen for TabNet:
    - Stage 1: Supervised base pretraining with Spectral Smoothness and foundational Physics loss.
               Allows TabNet's sparse attention masks to learn clean empirical ground motion
               correlations while preventing non-physical dips or crossovers in data-sparse bins.
    - Stage 2: PINN Calibration / Fine-Tuning with comprehensive physics constraints.
               Gently warps representations with lower learning rate to eliminate physical
               violations, enforce monotonic distance decay, and guarantee site amplification ordering.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model.network.to(device)
    if physics_loss_fn is not None:
        physics_loss_fn.to(device)

    stats = bundle.get_scaler_stats()
    smoothness_fn = SpectralSmoothnessLoss(
        scaler_y_mean=stats['y_mean'],
        scaler_y_std=stats['y_std'],
        sa_start_idx=1,
    ).to(device)

    train_ds = TensorDataset(
        torch.tensor(bundle.X_train, dtype=torch.float32),
        torch.tensor(bundle.y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(bundle.X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(bundle.y_val, dtype=torch.float32, device=device)

    all_records = []
    global_epoch = 0

    # =========================================================================
    # STAGE 1: Supervised Base Pretraining with Smoothness and Physics Guidance
    # =========================================================================
    if verbose:
        print("\n" + "=" * 70)
        print("STAGE 1: Supervised Base Pretraining (Data MSE + Smoothness + Physics)")
        print("=" * 70)

    opt_stage1 = torch.optim.AdamW(model.network.parameters(), lr=stage1_lr, weight_decay=weight_decay)
    sched_stage1 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_stage1, mode='min', factor=0.6, patience=5, min_lr=1e-6
    )
    es_stage1 = EarlyStopping(patience=patience, min_delta=1e-4)

    for ep in range(1, stage1_epochs + 1):
        global_epoch += 1
        model.network.train()
        train_data_loss = 0.0
        train_smooth_loss = 0.0
        train_phys_loss = 0.0
        train_total_loss = 0.0
        num_batches = 0

        for xb, yb in train_loader:
            if xb.size(0) < 2:
                continue
            xb, yb = xb.to(device), yb.to(device)

            opt_stage1.zero_grad()
            yp = model.network(xb)
            yp = yp[0] if isinstance(yp, tuple) else yp

            batch_data_loss = torch.mean((yp - yb) ** 2)
            batch_smooth_loss = smoothness_fn(yp, is_scaled=True)
            if physics_loss_fn is not None and stage1_lambda_phys > 0:
                batch_phys_loss, _ = physics_loss_fn(model.network)
            else:
                batch_phys_loss = torch.tensor(0.0, device=device)

            batch_loss = (
                batch_data_loss +
                lambda_smooth * batch_smooth_loss +
                stage1_lambda_phys * batch_phys_loss
            )

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), max_norm=2.0)
            opt_stage1.step()

            train_data_loss += float(batch_data_loss.item())
            train_smooth_loss += float(batch_smooth_loss.item())
            train_phys_loss += float(batch_phys_loss.item())
            train_total_loss += float(batch_loss.item())
            num_batches += 1

        train_data_loss /= max(1, num_batches)
        train_smooth_loss /= max(1, num_batches)
        train_phys_loss /= max(1, num_batches)
        train_total_loss /= max(1, num_batches)

        # Validation
        model.network.eval()
        with torch.no_grad():
            vyp = model.network(X_val_t)
            vyp = vyp[0] if isinstance(vyp, tuple) else vyp
            val_data_loss = float(torch.mean((vyp - y_val_t) ** 2).item())
            val_smooth_loss = float(smoothness_fn(vyp, is_scaled=True).item())
            if physics_loss_fn is not None and stage1_lambda_phys > 0:
                val_phys_loss_t, _ = physics_loss_fn(model.network)
                val_phys_loss = float(val_phys_loss_t.item())
            else:
                val_phys_loss = 0.0
            val_total_loss = val_data_loss + lambda_smooth * val_smooth_loss + stage1_lambda_phys * val_phys_loss

        lr_curr = opt_stage1.param_groups[0]['lr']
        sched_stage1.step(val_total_loss)

        record = {
            'epoch': global_epoch,
            'stage': 1,
            'train_data_loss': train_data_loss,
            'train_smooth_loss': train_smooth_loss,
            'train_phys_loss': train_phys_loss,
            'train_total_loss': train_total_loss,
            'val_data_loss': val_data_loss,
            'val_smooth_loss': val_smooth_loss,
            'val_phys_loss': val_phys_loss,
            'val_total_loss': val_total_loss,
            'lr': lr_curr,
        }
        all_records.append(record)

        if verbose and (ep == 1 or ep % 10 == 0 or ep == stage1_epochs):
            print(
                f"[Stage 1] Epoch {ep:03d} | "
                f"Train: {train_total_loss:.4f} (Data: {train_data_loss:.4f}, Phys: {train_phys_loss:.4f}) | "
                f"Val: {val_total_loss:.4f} (Data: {val_data_loss:.4f}, Phys: {val_phys_loss:.4f}) | "
                f"LR: {lr_curr:.2e}"
            )

        if es_stage1(val_total_loss, model.network):
            if verbose:
                print(f"[Stage 1] Early stopping triggered at epoch {ep}. Restoring best baseline weights.")
            break

    es_stage1.restore(model.network)

    # =========================================================================
    # STAGE 2: Physics-Informed (PINN) Calibration / Fine-Tuning
    # =========================================================================
    if physics_loss_fn is not None and stage2_epochs > 0:
        if verbose:
            print("\n" + "=" * 70)
            print("STAGE 2: Physics-Informed (PINN) Fine-Tuning & Constraint Calibration")
            print("=" * 70)

        opt_stage2 = torch.optim.AdamW(model.network.parameters(), lr=stage2_lr, weight_decay=weight_decay)
        sched_stage2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt_stage2, mode='min', factor=0.6, patience=5, min_lr=1e-6
        )
        es_stage2 = EarlyStopping(patience=patience, min_delta=1e-4)

        for ep in range(1, stage2_epochs + 1):
            global_epoch += 1
            model.network.train()
            train_data_loss = 0.0
            train_smooth_loss = 0.0
            train_phys_loss = 0.0
            train_total_loss = 0.0
            num_batches = 0

            for xb, yb in train_loader:
                if xb.size(0) < 2:
                    continue
                xb, yb = xb.to(device), yb.to(device)

                opt_stage2.zero_grad()
                yp = model.network(xb)
                yp = yp[0] if isinstance(yp, tuple) else yp

                batch_data_loss = torch.mean((yp - yb) ** 2)
                batch_smooth_loss = smoothness_fn(yp, is_scaled=True)
                batch_phys_loss, _ = physics_loss_fn(model.network)

                batch_loss = (
                    batch_data_loss +
                    lambda_smooth * batch_smooth_loss +
                    lambda_phys * batch_phys_loss
                )

                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.network.parameters(), max_norm=2.0)
                opt_stage2.step()

                train_data_loss += float(batch_data_loss.item())
                train_smooth_loss += float(batch_smooth_loss.item())
                train_phys_loss += float(batch_phys_loss.item())
                train_total_loss += float(batch_loss.item())
                num_batches += 1

            train_data_loss /= max(1, num_batches)
            train_smooth_loss /= max(1, num_batches)
            train_phys_loss /= max(1, num_batches)
            train_total_loss /= max(1, num_batches)

            # Validation
            model.network.eval()
            with torch.no_grad():
                vyp = model.network(X_val_t)
                vyp = vyp[0] if isinstance(vyp, tuple) else vyp
                val_data_loss = float(torch.mean((vyp - y_val_t) ** 2).item())
                val_smooth_loss = float(smoothness_fn(vyp, is_scaled=True).item())
                val_phys_loss_t, _ = physics_loss_fn(model.network)
                val_phys_loss = float(val_phys_loss_t.item())

                val_total_loss = (
                    val_data_loss +
                    lambda_smooth * val_smooth_loss +
                    lambda_phys * val_phys_loss
                )

            lr_curr = opt_stage2.param_groups[0]['lr']
            sched_stage2.step(val_total_loss)

            record = {
                'epoch': global_epoch,
                'stage': 2,
                'train_data_loss': train_data_loss,
                'train_smooth_loss': train_smooth_loss,
                'train_phys_loss': train_phys_loss,
                'train_total_loss': train_total_loss,
                'val_data_loss': val_data_loss,
                'val_smooth_loss': val_smooth_loss,
                'val_phys_loss': val_phys_loss,
                'val_total_loss': val_total_loss,
                'lr': lr_curr,
            }
            all_records.append(record)

            if verbose and (ep == 1 or ep % 10 == 0 or ep == stage2_epochs):
                print(
                    f"[Stage 2] Epoch {ep:03d} | "
                    f"Train Loss: {train_total_loss:.4f} (Data: {train_data_loss:.4f}, Phys: {train_phys_loss:.4f}) | "
                    f"Val Loss: {val_total_loss:.4f} (Data: {val_data_loss:.4f}, Phys: {val_phys_loss:.4f}) | "
                    f"LR: {lr_curr:.2e}"
                )

            if es_stage2(val_total_loss, model.network):
                if verbose:
                    print(f"[Stage 2] Early stopping triggered at epoch {ep}. Restoring calibrated model weights.")
                break

        es_stage2.restore(model.network)

    history_df = pd.DataFrame(all_records)
    return model, history_df
