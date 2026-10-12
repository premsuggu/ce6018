# TabNet Ground Motion Model (GMM) Suite

This directory documents the **TabNet Ground Motion Model** architecture, data pipeline, physics-informed regularization, and training suite for seismic ground motion prediction on the global NGA-West2 dataset.

---

## 1. Overview & High-Level Architecture

TabNet is an attentive, deep tabular architecture developed by Google Cloud AI (Arik & Pfister, 2021) that combines the interpretability of decision trees with the gradient-based optimization and expressive power of deep neural networks.

In this repository, TabNet is adapted for multi-period seismic ground motion prediction, predicting:
1. **Multi-Period Pseudo-Spectral Acceleration (PSA)** across **90 spectral periods** ($T = 0.010\text{ s}$ to $4.000\text{ s}$).
2. **Peak Ground Acceleration (PGA)** ($[N, 1]$).

### Feature Formulation (8D Input Vector)
The input features match the seismological representation:
$$\mathbf{x} = [R_{jb}, \log_{10}(R_{jb}), V_{s30}, \log_{10}(V_{s30}), M_w, \text{fault\_SS}, \text{fault\_RS}, \text{fault\_NM}]$$

* $R_{jb}$: Joyner-Boore distance ($\text{km}$), lower-bounded by $0.01\text{ km}$ to guarantee numerical stability of $\log_{10}(R_{jb})$.
* $V_{s30}$: Time-averaged shear-wave velocity in the top $30\text{ m}$ ($\text{m/s}$).
* $M_w$: Moment magnitude.
* $\text{fault\_SS}, \text{fault\_RS}, \text{fault\_NM}$: One-hot indicators for Strike-Slip ($SS$), Reverse/Thrust ($RS$), and Normal ($NM$) fault mechanisms derived from rake angle.

### Target Formulation (91D Output Vector)
The target space is evaluated in common logarithmic space ($\log_{10}$), standard for traditional empirical ground motion models:
$$\mathbf{y} = [\log_{10}(\text{PGA}), \log_{10}(\text{PSA}(T_1)), \dots, \log_{10}(\text{PSA}(T_{90}))]$$
Where $T \in \{0.010\text{ s}, \dots, 4.000\text{ s}\}$.

This 91-channel target vector is deliberately chosen because it represents the exact intersection between global NGA-West2 and regional Indian/Himalayan records (`India_ResP.csv`), enabling direct regional transfer learning with zero output-head surgery.

---

## 2. Repository & Source Code Structure

The active TabNet implementation lives in [`src/tabnet/`](../../src/tabnet/):

| Module | Purpose | Key Symbols |
| :--- | :--- | :--- |
| [`src/tabnet/dataset.py`](../../src/tabnet/dataset.py) | High-speed Calamine Excel ingestion, physical data screening, event-level train/val/test partitioning, and normalization caching. | [`clean_nga_tabular`](../../src/tabnet/dataset.py), [`split_tabular_events`](../../src/tabnet/dataset.py), [`prepare_nga_tabnet_bundle`](../../src/tabnet/dataset.py), [`TabNetDataBundle`](../../src/tabnet/dataset.py) |
| [`src/tabnet/model.py`](../../src/tabnet/model.py) | `TabNetRegressor` construction, checkpoint serialization/deserialization with embedded scaler metadata, and batch inference. | [`build_tabnet_regressor`](../../src/tabnet/model.py), [`save_tabnet_bundle`](../../src/tabnet/model.py), [`load_tabnet_bundle`](../../src/tabnet/model.py), [`predict_tabnet`](../../src/tabnet/model.py) |
| [`src/tabnet/loss.py`](../../src/tabnet/loss.py) | Data fidelity loss ($\text{MSE}$) and vectorized physics-informed regularization probing distance decay, curvature, magnitude scaling, soil amplification, and fault mechanisms. | [`LogDomainMSELoss`](../../src/tabnet/loss.py), [`TabNetPhysicsLoss`](../../src/tabnet/loss.py) |
| [`src/tabnet/trainer.py`](../../src/tabnet/trainer.py) | AdamW training loop with `ReduceLROnPlateau`, early stopping, gradient clipping, and combined loss optimization. | [`EarlyStopping`](../../src/tabnet/trainer.py), [`train_tabnet_with_physics`](../../src/tabnet/trainer.py) |
| [`src/tabnet/metrics.py`](../../src/tabnet/metrics.py) | Model evaluation across $\log_{10}$ and linear physical spaces, residual calculation, and per-period statistics. | [`evaluate_tabnet_predictions`](../../src/tabnet/metrics.py), [`compute_tabnet_residuals`](../../src/tabnet/metrics.py), [`per_period_tabnet_metrics`](../../src/tabnet/metrics.py) |

---

## 3. Modular Documentation Index

1. [Model Architecture Guide](model_architecture.md) — Detailed overview of TabNet's sequential decision steps, attentive transformers, sparse masks, and feature transformers.
2. [Physics-Informed Loss Guide](physics_loss.md) — Full mathematical formulations of the 6 synthetic probing constraints and the `eval()` mode batch normalization handling.
3. [Work Log & Benchmarks](work_log.md) — Chronological engineering milestones, test set evaluation metrics ($R^2 = 0.8939$), and 100% physical pass rates.

---

## 4. Quick Start Usage

### Training or Loading via Python API
```python
from src.tabnet import (
    prepare_nga_tabnet_bundle,
    build_tabnet_regressor,
    train_tabnet_staged,
    TabNetPhysicsLoss,
)

# 1. Prepare data bundle (Calamine engine, event-level split)
bundle = prepare_nga_tabnet_bundle(
    nga_path="dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx",
    test_size=0.15,
    val_size=0.15,
    random_seed=42,
)

# 2. Build model architecture
model = build_tabnet_regressor(
    cfg={'n_d': 32, 'n_a': 32, 'n_steps': 3, 'gamma': 1.3, 'lambda_sparse': 1e-3, 'lr': 3e-3},
    input_dim=bundle.input_dim,
    output_dim=bundle.output_dim,
    device="cuda",
)

# 3. Setup vectorized physics-informed loss regularizer
stats = bundle.get_scaler_stats()
physics_loss = TabNetPhysicsLoss(
    scaler_X_mean=stats['x_mean'],
    scaler_X_std=stats['x_std'],
    scaler_y_mean=stats['y_mean'],
    scaler_y_std=stats['y_std'],
    w_dist=3.5,
    w_mag=3.0,
    w_near=3.0,
    w_soil=3.0,
    w_fault=2.5,
    w_smooth=0.5,
)

# 4. Train model using continuous two-stage PINN scheduler
model, history_df = train_tabnet_staged(
    model=model,
    bundle=bundle,
    physics_loss_fn=physics_loss,
    stage1_epochs=60,
    stage2_epochs=30,
    stage1_lambda_phys=1.0,
    lambda_phys=3.5,
    batch_size=256,
)
```

### End-to-End Notebook
Open and run [`tabnet_nga.ipynb`](../../tabnet_nga.ipynb), which automatically loads the trained checkpoint `results/models/tabnet/seismic_tabnet_nga.zip` (`RETRAIN = False` by default) and reproduces all 10 diagnostic seismological plots and validation checks.
