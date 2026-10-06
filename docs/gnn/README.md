# Seismic Graph Neural Network (GNN) Engine

This directory documents the Graph Neural Network (GNN) architecture and training pipeline for seismic ground motion prediction. The implementation is based on the reference research notebook [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb).

---

## 1. Overview & High-Level Architecture

Traditional Ground Motion Models (GMMs / GMPEs) treat recording stations as isolated rows in a table. In contrast, **SeismicGNN** models an earthquake as a **spatial graph** where recording stations form a network of nodes connected by spatial proximity edges.

### Graph Formulation
* **Graph Entity:** One graph = One earthquake event (`EQID`).
* **Nodes:** Recording stations measuring that specific earthquake event.
* **Edges:** K-Nearest Neighbors ($k=4$) between station coordinates (`Station Latitude`, `Station Longitude`) computed using the spherical Haversine metric.
* **Edge Attributes (3D):** $[\Delta R_{jb}, \Delta V_{s30}, D_{\text{haversine\_km}}]$ (undirected, mean-reduced).
* **Node Features (8D):** $[R_{jb}, \ln(R_{jb}), V_{s30}, \ln(V_{s30}), M_w, \text{fault\_SS}, \text{fault\_RS}, \text{fault\_NM}]$ ($R_{jb}$ clipped at 0.01 to prevent $\ln(0)$).
* **Targets:** Multi-period Pseudo-Spectral Acceleration $\ln(\text{PSA})$ ($[N, 90]$ harmonized periods from $0.010\text{ s}$ to $4.000\text{ s}$, or $[N, 106]$ on full NGA) and Peak Ground Acceleration $\ln(\text{PGA})$ ($[N, 1]$).

---

## 2. Source Code Modules (`src/gnn/`)

The modular source code in `src/gnn/` is structured as follows:

| Module | Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| [`src/gnn/dataset.py`](../../src/gnn/dataset.py) | Data cleaning, physical screening, Haversine/Rupture KNN graph compilation, event-level train/val/test splits, and PyG DataLoaders for both global (NGA-West2) and regional (India_ResP) catalogs. | `clean_nga_flatfile`, `clean_india_resp`, `build_seismic_graphs`, `build_india_graphs`, `split_seismic_graphs`, `compute_normalization_stats`, `create_dataloaders` |
| [`src/gnn/model.py`](../../src/gnn/model.py) | PyTorch Geometric GNN architectures preserving the exact specifications from `GNN.ipynb` with flexible output period counts and graceful weight slicing. | `SeismicGNN`, `SeismicGNN_3Layer`, `load_seismic_gnn` |
| [`src/gnn/loss.py`](../../src/gnn/loss.py) | Multi-task loss functions and Physics-Informed Neural Network (PINN) regularization. | `DualMSELoss`, `PhysicsPINNLoss` |
| [`src/gnn/trainer.py`](../../src/gnn/trainer.py) | Training loop with `ReduceLROnPlateau`, early stopping, and physics fine-tuning. | `EarlyStopping`, `train_gnn`, `finetune_pinn` |
| [`src/gnn/metrics.py`](../../src/gnn/metrics.py) | Log and physical space metrics, residual extraction, and 3-component sigma decomposition ($\sigma_{\text{tot}}, \tau, \phi$). | `evaluate_gnn`, `compute_residuals`, `decompose_sigma`, `per_period_metrics` |

---

## 3. Modular Documentation Index

1. [Graph Formulation & Screening Guide](graph_formulation.md) — Comprehensive details on Haversine distance, node features, edge attributes, and data screening.
2. [Model Architecture Guide](model_architecture.md) — In-depth breakdown of `NNConv`, Edge MLPs, skip connections, dual readout heads, and normalization buffers.
3. [PINN Physics Calibration Guide](pinn_calibration.md) — Details on the 3-node ring topology synthetic probe mechanism, soil amplification, and fault mechanism constraints.
4. [Loss Functions & Regularization Guide](loss_functions.md) — Multi-level explanation of DualMSELoss, PINN physics loss terms, and curve smoothness analysis.
5. [Himalayan Transfer Learning Guide](transfer_learning.md) — Regional transfer learning workflow, period harmonization (90 PSA + 1 PGA), staged fine-tuning, and notebook usage.
6. [Work Log](work_log.md) — Chronological log of implementation milestones and test verifications.
