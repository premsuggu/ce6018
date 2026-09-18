# Himalayan Seismic GNN Transfer Learning Guide

This document details the transfer learning methodology, data harmonization, and fine-tuning pipeline used to adapt the global pre-trained **NGA-West2 Graph Neural Network** ([`seismic_gnn.pt`](../../results/models/gnn/seismic_gnn.pt)) to the regional **Himalayan / Indian Ground Motion Dataset** ([`dataset/India_ResP.csv`](../../dataset/India_ResP.csv)).

The complete interactive pipeline is implemented in [`gnn_him.ipynb`](../../gnn_him.ipynb).

---

## 1. Motivation & Challenge

Regional ground motion datasets in active tectonic collision zones (like the Himalayas) often suffer from **data scarcity**:
- The global NGA-West2 dataset contains **21,540 records** across hundreds of earthquakes, providing rich representations of spatial attenuation, source rupture dynamics, and site effects.
- The regional Himalayan dataset ([`dataset/India_ResP.csv`](../../dataset/India_ResP.csv)) contains **588 records** across 113 events.

Directly training a deep Graph Neural Network from scratch on 588 records risks severe overfitting and unphysical behavior. **Transfer learning** transfers the general physics of wave propagation learned from NGA-West2 while adapting the model to the regional crustal attenuation and shallow site conditions of the Himalayan belt.

---

## 2. Harmonized Output Structure (90 PSA Periods + 1 PGA)

In early modeling, direct transfer learning was complicated by differing target periods (e.g. 111 periods in NGA vs. 90 periods in India_ResP).

By standardizing both the NGA source GNN and the Himalayan target pipeline to the **exact intersection of spectral periods**, both models now share identical dimensions:

| Component | NGA Source Model | Himalayan Target Dataset | Transfer Compatibility |
| :--- | :--- | :--- | :--- |
| **PSA Periods** | **90 periods** ($T = 0.010\text{ s}$ to $4.000\text{ s}$) | **90 periods** (`D_T0.01` to `D_T4`) | **100% exact numerical match** |
| **PGA** | 1 output (`readout_pga`) | 1 output (`PGA` column) | **100% exact match** |
| **Readout Weight** | `[90, 64]` (`readout_psa.2.weight`) | `[90, 64]` | **Direct load, zero slicing needed** |
| **PGA Weight** | `[1, 32]` (`readout_pga.2.weight`) | `[1, 32]` | **Direct load, zero slicing needed** |

> [!NOTE]
> Why stop at $T = 4.000\text{ s}$?
> Indian strong-motion instruments in the regional catalog used bandpass filtering with lower cutoff frequencies around $0.20 - 0.25\text{ Hz}$, meaning reliable recordings above $4.0\text{ s}$ do not exist in the regional flatfile. Restricting NGA outputs to $T \le 4.0\text{ s}$ aligns the model with physical measurement boundaries.

---

## 3. Data Cleaning & Feature Mapping ([`src/gnn/dataset.py`](../../src/gnn/dataset.py))

The regional flatfile (`India_ResP.csv`) is cleaned using [`clean_india_resp`](../../src/gnn/dataset.py#L358):

```python
from src.gnn import clean_india_resp

df_clean = clean_india_resp(df_raw, periods=PSA_COLS, clip_rjb=0.01)
```

### Feature Transformation Mapping:
1. **Magnitude ($M_w$):** Extracted from `M` column.
2. **Distance ($R_{jb}$):** Extracted from `RJB`, clipped at $\ge 0.01\text{ km}$ to avoid $\ln(0)$, transformed to $\ln(R_{jb})$.
3. **Epicentral Distance ($R_{\text{epi}}$):** Extracted from `Repi` column.
4. **Site Velocity ($V_{s30}$):** Mapped from NEHRP site class `Vs30Sc` using median proxy velocities:
   $$\text{A} \to 1500.0\text{ m/s},\quad \text{B} \to 1067.7\text{ m/s},\quad \text{C} \to 523.1\text{ m/s},\quad \text{D} \to 254.6\text{ m/s},\quad \text{E} \to 150.0\text{ m/s}$$
   transformed to $\ln(V_{s30})$.
5. **Fault Mechanism:** Encoded into one-hot indicators from `FM_Type`:
   - `Thrust` $\to \text{fault\_RS} = 1.0, \text{fault\_SS} = 0.0, \text{fault\_NM} = 0.0$
   - `Strike-slip` $\to \text{fault\_SS} = 1.0, \text{fault\_RS} = 0.0, \text{fault\_NM} = 0.0$
   - `Normal (down-dip extension)` $\to \text{fault\_NM} = 1.0, \text{fault\_SS} = 0.0, \text{fault\_RS} = 0.0$
   - `Oblique-Thrust (Reverse+SS)` $\to \text{fault\_RS} = 0.5, \text{fault\_SS} = 0.5, \text{fault\_NM} = 0.0$
6. **Node Feature Vector (8D):** $[R_{jb}, \ln(R_{jb}), V_{s30}, \ln(V_{s30}), M_w, \text{fault\_SS}, \text{fault\_RS}, \text{fault\_NM}]$, perfectly matching the NGA model schema.

---

## 4. Graph Topology without Station Coordinates

The Indian flatfile provides station codes (`BAIT`, `DAUK`) rather than latitude/longitude coordinates. [`build_india_graphs`](../../src/gnn/dataset.py#L442) constructs spatial edges using rupture-relative coordinates:
- Each graph corresponds to one earthquake event (`EvID`).
- Recording stations within that event are nodes.
- Spatial edges are built using $k$-Nearest Neighbors ($k = \min(4, N-1)$) evaluated on the 2D rupture distance space $[R_{jb}, R_{\text{epi}}]$.
- **Edge Attributes (3D):**
  $$\mathbf{e}_{ij} = \left[ |\Delta R_{jb}|,\; |\Delta V_{s30}|,\; |\Delta R_{\text{epi}}| \right]$$
  This directly satisfies the 3-dimensional edge input requirement of `edge_nn1` and `edge_nn2` in `SeismicGNN`.

---

## 5. Two-Stage Transfer Learning Protocol

```mermaid
flowchart TD
    A["Pre-trained NGA-West2 GNN Checkpoint\n(seismic_gnn.pt: 90 PSA + 1 PGA)"] --> B["Stage 0: Zero-Shot Baseline\n(Direct Evaluation on Himalayan Test Set)"]
    B --> C["Stage 1: Readout Head Adaptation\n(Freeze conv1, conv2, edge_nn; train readout_psa, readout_pga; lr=1e-3)"]
    C --> D["Stage 2: Physics-Informed Fine-Tuning\n(Unfreeze all layers; low lr=1e-4; DualMSELoss + PhysicsPINNLoss)"]
    D --> E["Himalayan Transfer Model Checkpoint\n(seismic_gnn_him.pt)"]
    E --> F["Universal Plotting & Seismological Diagnostics\n(Attenuation, Spectra, Residuals, Sigma Decomposition)"]
```

### Stage 0: Zero-Shot Baseline
The pre-trained NGA model is evaluated directly on the Himalayan test set without any weight modification to quantify the raw domain transfer gap.

### Stage 1: Frozen-Backbone Readout Adaptation
- **Frozen:** `conv1`, `conv2`, `edge_nn1`, `edge_nn2`.
- **Trainable:** `readout_psa` (136 $\to$ 64 $\to$ 90) and `readout_pga` (136 $\to$ 32 $\to$ 1).
- **Objective:** Quickly calibrate the output scaling and regional ground motion offset without corrupting the deep spatial feature representations.
- **Optimizer:** Adam ($\text{lr} = 10^{-3}$, weight decay $= 10^{-4}$), 60 epochs.

### Stage 2: End-to-End PINN Fine-Tuning
- **Trainable:** All layers.
- **Objective:** Fine-tune spatial convolution filters with a low learning rate ($\text{lr} = 10^{-4}$) to capture regional wave attenuation while enforcing physical constraints:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DualMSE}} + \lambda_{\text{phys}} \mathcal{L}_{\text{PINN}}$$
  where $\mathcal{L}_{\text{PINN}}$ enforces:
  1. **Soil Amplification:** Soft soil ($V_{s30}=120$) $>$ Rock ($V_{s30}=760$) $>$ Hard rock ($V_{s30}=1160$).
  2. **Fault Mechanism Ordering:** Reverse (Thrust) $>$ Strike-Slip $>$ Normal on short periods.

---

## 6. How to Run

1. **Verify Pre-trained NGA Model Checkpoint:**
   Ensure [`results/models/gnn/seismic_gnn.pt`](../../results/models/gnn/seismic_gnn.pt) is present with 90 target periods.

2. **Execute Jupyter Notebook:**
   Open and run [`gnn_him.ipynb`](../../gnn_him.ipynb).
   - Automatically loads `dataset/India_ResP.csv`.
   - Generates event-level graphs and splits.
   - Executes Stage 1 and Stage 2 transfer learning.
   - Saves final checkpoint to `results/models/gnn/seismic_gnn_him.pt`.
   - Saves all diagnostic figures to `results/plots/gnn_him/`.

3. **Automated Unit & Integration Tests:**
   ```bash
   python -m pytest tests/gnn/test_him_pipeline.py
   ```
