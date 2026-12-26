# SeismicGNN Architecture Guide

> **v2 (Dec 2026).** The architecture below is unchanged, but the sizes are now tuned with Optuna under the
> shared protocol (`results/tuning/gnn_nga_best.json`): **hidden1 = 256, hidden2 = 64, k = 8 neighbours,
> lr = 0.018, weight decay 2.7e-4, batch 16 graphs**, SiLU, mean aggregation, 90 PSA outputs. Edge attributes are
> `[|ΔRjb|, |ΔVs30|, |ΔRepi|]` (not haversine km, see [graph_formulation.md](graph_formulation.md)).
> `load_seismic_gnn` infers depth and sizes from the checkpoint weights. Memory note: `edge_nn2` emits a
> hidden1 × hidden2 matrix per edge, so memory grows with hidden1 · hidden2 · edges per batch.


This document explains the neural network architecture implemented in [`src/gnn/model.py`](../../src/gnn/model.py), directly adhering to the architecture formulated in [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb).

---

## 1. Network Overview

`SeismicGNN` is an **Edge-Conditioned Convolutional Graph Neural Network** (`NNConv`) designed to model spatial correlations between recording stations while predicting multi-period response spectra and PGA.

```
Node Inputs (8D) ──► Input Normalization (x_mean, x_std) ────────────────────────┐
                                    │                                             │ (Skip Connection)
                                    ▼                                             │
                            NNConv 1 (8 -> 256)                                   │
                           ▲ [Edge MLP 1 (3D -> 32 -> 2048)]                      │
                                    │                                             │
                                  ReLU                                            │
                                    │                                             │
                                    ▼                                             │
                            NNConv 2 (256 -> 128)                                 │
                           ▲ [Edge MLP 2 (3D -> 32 -> 32768)]                     │
                                    │                                             │
                                  ReLU                                            │
                                    │                                             │
                                    ▼                                             │
                          Node Embedding (128D)                                   │
                                    │                                             │
                                    ├─────────────────────────────────────────────┘
                                    ▼
                         Concatenation (128 + 8 = 136D)
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
          Linear(136 -> 64)                   Linear(136 -> 32)
                  │                                   │
                ReLU                                ReLU
                  │                                   │
          Linear(64 -> 106)                   Linear(32 -> 1)
                  ▼                                   ▼
          ln(PSA) Predictions                 ln(PGA) Prediction
```

---

## 2. Mathematical Components

### A. Edge-Conditioned Convolution (`NNConv`)
Traditional GCNs use fixed scalar weights for edges. In seismic networks, the spatial relationship between two stations depends strongly on their physical difference in distance ($\Delta R_{jb}$), site velocity difference ($\Delta V_{s30}$), and geometric separation ($D_{\text{haversine}}$).

`NNConv` dynamically generates the filter matrix $\mathbf{\Theta}(\mathbf{e}_{ij})$ for each edge using a dedicated sub-network (Edge MLP):
$$\mathbf{h}_i^{(l+1)} = \mathbf{\Theta}_{\text{root}}^{(l)} \mathbf{h}_i^{(l)} + \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \mathbf{h}_j^{(l)} \cdot h_{\mathbf{\Theta}}^{(l)}(\mathbf{e}_{ij})$$

* **Edge MLP 1:**
  $$\mathbf{e}_{ij} \in \mathbb{R}^3 \xrightarrow{\text{Linear}} \mathbb{R}^{32} \xrightarrow{\text{ReLU}} \mathbb{R}^{32} \xrightarrow{\text{Linear}} \mathbb{R}^{8 \times 256}$$
* **Edge MLP 2:**
  $$\mathbf{e}_{ij} \in \mathbb{R}^3 \xrightarrow{\text{Linear}} \mathbb{R}^{32} \xrightarrow{\text{ReLU}} \mathbb{R}^{32} \xrightarrow{\text{Linear}} \mathbb{R}^{256 \times 128}$$

### B. Persistent Normalization Buffers
To prevent training-serving skew, normalization parameters are stored directly inside the model as PyTorch buffers:
```python
self.register_buffer('x_mean', x_mean)
self.register_buffer('x_std', x_std)
self.register_buffer('e_mean', e_mean)
self.register_buffer('e_std', e_std)
```
When `torch.save(model.state_dict(), path)` is called, all normalization statistics are saved automatically with the weights.

### C. Residual Skip Connection
Graph convolutions can suffer from over-smoothing if deep message passing dilutes high-frequency local site conditions ($V_{s30}$ at the specific station).
By concatenating the normalized input $\mathbf{x}_{\text{norm}}$ directly before the readout MLPs:
$$\mathbf{z}_i = \left[ \mathbf{h}_i^{(2)} \,\|\, \mathbf{x}_{\text{norm}, i} \right] \in \mathbb{R}^{128 + 8 = 136}$$
the readout heads retain direct access to the local site velocity and station distance alongside the neighborhood-aggregated spatial context.

### D. Dual Readout Heads
* **PSA Readout:** $\mathbb{R}^{136} \rightarrow \mathbb{R}^{64} \rightarrow \mathbb{R}^{\text{NUM\_PERIODS}}$ (90 harmonized spectral periods from $T = 0.010\text{ s}$ to $4.000\text{ s}$ for transfer compatibility, or 106/111 on full NGA-West2).
* **PGA Readout:** $\mathbb{R}^{136} \rightarrow \mathbb{R}^{32} \rightarrow \mathbb{R}^1$ (Peak Ground Acceleration).

### E. Smooth Activation Functions (`SiLU` / Swish)
To ensure continuous, physically realistic attenuation curves without piecewise-linear kinks ("elbows"), `SeismicGNN` uses **`SiLU`** (Sigmoid Linear Unit / Swish, $x \cdot \sigma(x)$) as its default activation across Edge MLPs, convolution outputs, and readout heads.
* **$C^\infty$ Differentiability:** Eliminates the gradient discontinuities of `ReLU` ($\max(0, x)$).
* **Configurability:** Controlled via the `act` parameter (`'silu'`, `'gelu'`, `'relu'`).
* **Backward Compatibility:** `load_seismic_gnn` detects whether checkpoints were saved with `'relu'` or `'silu'`, ensuring existing models load without error.
