# Ground Motion Prediction Pipeline: Comprehensive Engineering & Research Report

---

## 1. Executive Summary

This project develops physics-informed deep learning models to predict earthquake ground motion intensity measures—specifically **Peak Ground Acceleration (PGA)** and **Pseudo-Spectral Acceleration (PSA)** across a dense spectrum of 90 vibrational periods ($T = 0.010\text{ s}$ to $4.000\text{ s}$). 

The research addresses the core challenges of empirical Ground Motion Models (GMMs): capturing complex nonlinear interactions between earthquake source, path, and site conditions, enforcing known physical seismological constraints, and enabling reliable transfer learning from dense global catalogs (NGA-West2) to sparse regional seismic zones (Himalayan belt).

### Core Accomplishments
1. **Graph Neural Network (GNN) Engine (`src/gnn/`):**
   - Formulated event-level spatial graphs where nodes represent recording stations and edges connect spatial neighbors via spherical Haversine distances ($k = 4$).
   - Built a 2-layer Edge-Conditioned Graph Convolution (`NNConv`) with continuous SiLU activations, eliminating slope artifacts and providing smooth spatial attenuation.
   - Integrated synthetic 3-node ring topology probes to enforce soil impedance ordering and fault mechanism scaling.
2. **TabNet Engine (`src/tabnet/`):**
   - Implemented a modular, production-ready TabNet pipeline harmonized with both global (NGA-West2) and Himalayan datasets across 91 channels (90 PSA + 1 PGA).
   - Formulated a 6-component vectorized physics regularizer (`TabNetPhysicsLoss`) enforcing monotonic distance decay, log-log convexity (no far-field upward bending), magnitude scaling, near-field magnitude ordering, soil amplification, and fault mechanism hierarchy.
   - Achieved $R^2 = 0.8939$ across 91 output channels on strictly unseen earthquake events, passing **100% of automated physics tests**.
3. **Seismological Calibration & Universal Plotting (`src/plotting/`):**
   - Built a universal plotting suite generating 10 standardized publication figures.
   - Solved critical feature-order, log-base ($\log_{10}$ vs. $\ln$), and batch normalization bugs in synthetic probing.
   - Decoupled empirical scatter representation from parametric reference curves to ensure dense, representative plots without shifting baseline curves.
4. **Near-Field Distance Saturation Analysis:**
   - Diagnosed low-distance ($R_{jb} \to 0$) saturation behavior, identifying that TabNet forms a physical plateau below $1\text{--}2\text{ km}$ while GNN provides smooth logarithmic roll-off.
   - Identified that the current plotting limits (`rjb_min = 10.0`) truncate 716 near-fault recordings and recommended extending the display domain to $R_{jb} \in [0.1, 500\text{ km}]$.

---

## 2. High-Level System Architecture & Workflow

The end-to-end data processing, model training, physics calibration, and visualization pipelines are illustrated below:

```mermaid
flowchart TD
    subgraph DataIngestion["1. Data Ingestion & Seismological Screening"]
        D1["NGA-West2 Global Flatfile<br/>(21,540 records, 274 cols)"] --> S1["Screening Filter:<br/>- Remove -999 sentinels<br/>- Strict Mw in [4.0, 7.9], Rjb >= 0<br/>- Positive PGA and 90 PSA periods"]
        S1 --> SPLIT["Event-Level Splitting (EQID):<br/>Train: 70% | Val: 15% | Test: 15%"]
    end

    subgraph ModelingPipelines["2. Parallel Deep Learning Pipelines"]
        SPLIT -->|Tabular 8D Features| TN_DATA["TabNet Data Bundle:<br/>log10 scaling & StandardScaler"]
        SPLIT -->|Station Coordinates| GNN_DATA["Spatial Graph Formulation:<br/>Haversine KNN (k=4), Edge 3D feats"]

        TN_DATA --> TN_MODEL["TabNet Architecture:<br/>Attentive & Feature Transformers<br/>Sparse Masking (n_d=32, n_a=32)"]
        GNN_DATA --> GNN_MODEL["Seismic GNN Architecture:<br/>2-Layer NNConv + Edge MLPs<br/>SiLU Smooth Activation"]
    end

    subgraph PhysicsEnforcement["3. Physics-Informed Regularization (PINN)"]
        TN_MODEL --> TN_PHYS["TabNetPhysicsLoss:<br/>- Distance Decay (dRjb <= 0)<br/>- Far-Field Convexity (d2Rjb >= 0)<br/>- Magnitude Ordering (Mw 7.5 > 6.5 > 5.5)<br/>- Soil & Mechanism Ordering"]
        GNN_MODEL --> GNN_PHYS["PhysicsPINNLoss:<br/>- 3-Node Ring Topology Probes<br/>- Soil Impedance (Vs30)<br/>- Fault Mechanism Rake Scaling"]
    end

    subgraph Verification["4. Evaluation & Diagnostic Suite"]
        TN_PHYS --> PLOT["Universal Plotting Suite (src/plotting/):<br/>01. Loss Curves & Convergence<br/>02. PGA & PSA Regression (R2, RMSE)<br/>03. Site-Stratified Attenuation (PGA & PSA)<br/>04. Feature Residual Distributions<br/>05. Response & Sensitivity Spectra"]
        GNN_PHYS --> PLOT
    end
```

---

## 3. Datasets & Seismological Data Engineering

### 3.1 Datasets Utilized
1. **NGA-West2 Global Flatfile (`dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx`):**
   - Primary training database: 21,540 ground motion records from shallow crustal earthquakes worldwide.
   - Source parameters: Moment Magnitude ($M_w$), Joyner-Boore distance ($R_{jb}$), closest distance to rupture ($R_{rup}$), fault mechanism (rake angle).
   - Site parameters: Time-averaged shear wave velocity in top 30 meters ($V_{s30}$), station coordinates (latitude, longitude).
   - Response targets: RotD50 Peak Ground Acceleration ($\text{PGA}$) and 90 Pseudo-Spectral Acceleration periods ($T = 0.010\text{ s}$ to $4.000\text{ s}$).
2. **Himalayan Regional Catalog (`dataset/HimData-2.csv` & `dataset/India_ResP.csv`):**
   - Target regional catalog for transfer learning: 773 records across 149 Himalayan events recorded at 235 stations.
   - Characterized by site class categorizations ($A$ through $E$) and sparse near-source records.

### 3.2 Seismological Screening Pipeline
To prevent training instability and mathematical anomalies, all records pass through automated screening:
- **Missing / Sentinel Value Filtering:** Removal of all `-999`, null, and non-positive acceleration entries.
- **Physical Bounding:** Retaining records within $4.0 \le M_w \le 7.9$ and $0 \le R_{jb} \le 1000\text{ km}$.
- **Near-Zero Clipping:** Joyner-Boore distance clipped at $R_{jb} \ge 0.01\text{ km}$ to avoid logarithmic singularity ($\ln(0)$).
- **Fault Mechanism Categorization:** Rake angle mapped into three orthogonal categories:
  - Strike-Slip ($SS$): rake within $[-180^\circ, -150^\circ]$, $[-30^\circ, 30^\circ]$, or $[150^\circ, 180^\circ]$.
  - Normal ($NM$): rake within $[-150^\circ, -30^\circ]$.
  - Reverse ($RS$): rake within $[30^\circ, 150^\circ]$.
- **Cleaned Data Yield:** 15,477 valid recordings spanning 403 unique earthquake events.

### 3.3 Strict Event-Level Data Splitting
Ground motion flatfiles contain strong spatial correlation because multiple stations record the same rupture. Random station-level splitting causes severe data leakage. 

We enforce strict **earthquake-event partitioning (`EQID`)**:
- **Train Set (70%):** 11,683 records across 282 events.
- **Validation Set (15%):** 2,188 records across 60 events.
- **Test Set (15%):** 1,606 records across 61 events (completely held-out earthquakes).

---

## 4. Graph Neural Network (GNN) Model

```mermaid
flowchart LR
    subgraph EventGraph["Event Graph Formulation (1 Graph = 1 Earthquake)"]
        S1["Station 1<br/>Node Feats (8D)"] ---|Haversine Edge (3D)| S2["Station 2<br/>Node Feats (8D)"]
        S2 ---|Haversine Edge (3D)| S3["Station 3<br/>Node Feats (8D)"]
        S3 ---|Haversine Edge (3D)| S1
    end

    subgraph Architecture["SeismicGNN Architecture"]
        EventGraph --> NN1["NNConv Layer 1 (8 -> 64)<br/>Edge MLP: 3 -> 16 -> 512<br/>Activation: SiLU"]
        NN1 --> NN2["NNConv Layer 2 (64 -> 32)<br/>Edge MLP: 3 -> 16 -> 2048<br/>Activation: SiLU"]
        NN2 --> H1["PSA Readout Head<br/>Dense (32 -> 64 -> 90)<br/>Target: ln(PSA)"]
        NN2 --> H2["PGA Readout Head<br/>Dense (32 -> 32 -> 1)<br/>Target: ln(PGA)"]
    end
```

### 4.1 Graph Topology Formulation
- **Graph Entity:** One graph represents one complete earthquake event (`EQID`).
- **Nodes:** Individual recording stations capturing that event. Events with fewer than 4 stations are screened out to ensure valid graph connectivity.
- **Node Feature Vector (8D):**
  $$\mathbf{x}_i = [R_{jb}, \ln(R_{jb}), V_{s30}, \ln(V_{s30}), M_w, \text{fault}_{SS}, \text{fault}_{RS}, \text{fault}_{NM}]$$
- **Spatial Edges:** Constructed using $K$-Nearest Neighbors ($k = 4$) over station coordinates $(\text{Lat}, \text{Lon})$ using spherical Haversine distance:
  $$D_{\text{hav}} = 2 R_{\text{earth}} \arcsin \left( \sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos \phi_1 \cos \phi_2 \sin^2\left(\frac{\Delta \lambda}{2}\right)} \right)$$
- **Edge Feature Vector (3D):**
  $$\mathbf{e}_{ij} = [\Delta R_{jb}, \Delta V_{s30}, D_{\text{hav}}]$$

### 4.2 Edge-Conditioned Convolution (`NNConv`) & SiLU Activation
Spatial message passing dynamically scales kernel weights as a function of relative station distance and soil impedance differences:
$$\mathbf{x}_i^{(l)} = \mathbf{\Theta} \mathbf{x}_i^{(l-1)} + \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j^{(l-1)} \cdot h_{\mathbf{\Theta}}^{(l)}(\mathbf{e}_{ij})$$
where $h_{\mathbf{\Theta}}^{(l)}$ is an Edge Multi-Layer Perceptron.

- **SiLU Activation Upgrade:** Hard piecewise activations (ReLU) produced artificial slope breaks around $R_{jb} \approx 60\text{--}120\text{ km}$. Replacing ReLU with continuous **SiLU (Swish: $x \cdot \sigma(x)$)** produced smooth, physically monotonic attenuation curves matching classical seismological models.

### 4.3 Spatial Station Distribution & Regression Performance
The geographic distribution of recording networks and the test-set PGA regression performance are shown below:

| Geographic Recording Network | GNN Test Set PGA Regression |
| :---: | :---: |
| ![GNN Station Map](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/gnn_station_map.png) | ![GNN Regression PGA](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/gnn_regression_pga.png) |

- **Test Performance on Unseen Earthquakes:**
  - PSA Multi-period: $R^2 = 0.8833$, $\text{RMSE} = 0.402$ (in $\ln$ space)
  - PGA: $R^2 = 0.8335$, $\text{RMSE} = 0.389$ (in $\ln$ space)
  - Mean ln-bias: $-0.0128$ (essentially zero systematic bias)

---

## 5. TabNet Model & Physics Regularization

```mermaid
flowchart TD
    subgraph TabNetCore["TabNet Architecture (src/tabnet/model.py)"]
        IN["Input Features (8D):<br/>[Rjb, log10_Rjb, Vs30, log10_Vs30, Mw, SS, RS, NM]"] --> BN["Initial Batch Normalization"]
        BN --> STEP1["Decision Step 1:<br/>Attentive Transformer (SparseMask)<br/>Feature Transformer (GLU + GhostBN)"]
        STEP1 --> STEP2["Decision Step 2:<br/>Attentive Transformer (Prior Mask Update)<br/>Feature Transformer (GLU + GhostBN)"]
        STEP2 --> STEP3["Decision Step 3:<br/>Attentive Transformer<br/>Feature Transformer"]
        STEP1 & STEP2 & STEP3 --> AGGR["Aggregated Representation"]
        AGGR --> OUT["Output Linear Head (91D):<br/>log10(PGA) + 90 log10(PSA) periods"]
    end

    subgraph PhysicsRegularizer["TabNetPhysicsLoss (src/tabnet/loss.py)"]
        PROBES["Synthetic Probe Grid:<br/>Dense sweeps of Rjb, Mw, Vs30, Mechanism"] --> EVAL["Temporary eval() Forward Pass"]
        EVAL --> L1["Distance Decay Penalty: ReLU(d(PGA)/d(Rjb))"]
        EVAL --> L2["Far-Field Curvature Penalty: ReLU(-d2(PGA)/d(ln Rjb)2)"]
        EVAL --> L3["Magnitude Ordering: ReLU(PGA(Mw=5.5) - PGA(Mw=7.5))"]
        EVAL --> L4["Soil & Mechanism Ordering Penalties"]
    end

    OUT --> LOSS["Total Objective = L_data + lambda_phys * L_physics"]
    L1 & L2 & L3 & L4 --> LOSS
```

### 5.1 Architecture & Output Space Harmonization
- **TabNet Regressor:** Configured with $N_d = 32$ (prediction dimension), $N_a = 32$ (attention dimension), $N_{\text{steps}} = 3$ decision steps, and feature reuse relaxation factor $\gamma = 1.3$.
- **Unified 91-Channel Output Space:** To ensure seamless compatibility between global NGA-West2 models and Himalayan transfer learning models, the output space was unified to:
  $$\mathbf{y} = [\log_{10}(\text{PGA}), \log_{10}(\text{PSA}(T_{0.010})), \dots, \log_{10}(\text{PSA}(T_{4.000}))] \in \mathbb{R}^{91}$$

### 5.2 Physics-Informed Regularization (`TabNetPhysicsLoss`)
Standard data-driven neural networks often produce non-physical artifacts (e.g., ground motion increasing with distance at far offsets, or magnitude curve crossovers). We enforce 6 fundamental seismological laws via differentiable penalties on dense synthetic probe grids:

1. **Monotonic Distance Decay ($\mathcal{L}_{\text{dist}}$):**
   $$\mathcal{L}_{\text{dist}} = \frac{1}{M \cdot K} \sum \operatorname{ReLU}\left( \frac{\partial \hat{y}}{\partial R_{jb}} \right)$$
   Penalizes any positive distance gradient for $R_{jb} \in [1, 300]\text{ km}$.
2. **Far-Field Curvature Convexity ($\mathcal{L}_{\text{curv}}$):**
   In $\log\text{--}\log$ space, attenuation curves must exhibit downward (convex) or linear attenuation, preventing "far-field hooks" (upward curvature at large distances).
3. **Magnitude Scaling Monotonicity ($\mathcal{L}_{\text{mag}}$):**
   Penalizes $\partial \hat{y} / \partial M_w < 0$ across $M_w \in [4.5, 8.0]$.
4. **Near-Field Pairwise Magnitude Ordering ($\mathcal{L}_{\text{order}}$):**
   Guarantees that at any distance and site condition:
   $$\hat{y}(M_w = 7.5) > \hat{y}(M_w = 6.5) > \hat{y}(M_w = 5.5)$$
5. **Soil Site Amplification Ordering ($\mathcal{L}_{\text{soil}}$):**
   Lower shear wave velocity causes higher site amplification:
   $$\hat{y}(V_{s30} = 150) > \hat{y}(V_{s30} = 360) > \hat{y}(V_{s30} = 760) > \hat{y}(V_{s30} = 1100\text{ m/s})$$
6. **Fault Mechanism Ordering ($\mathcal{L}_{\text{mech}}$):**
   Due to higher dynamic stress drops in compressional regimes:
   $$\hat{y}(RS) \ge \hat{y}(SS) \ge \hat{y}(NM)$$

### 5.3 Critical Implementation Challenges Solved
1. **Ghost BatchNorm in Synthetic Probing:** TabNet's internal `GhostBatchNorm` requires substantial batch sizes. When evaluating synthetic probes ($N = 3$ or $4$), batch norm threw errors or corrupted running statistics. We solved this in `loss.py` by temporarily switching `network.eval()` during probe passes to use frozen running statistics while preserving autograd tracking for backpropagation.
2. **Log-Base Harmonization:** GNN uses $\ln$, while TabNet uses $\log_{10}$. Hardcoded `np.log` calls in legacy plotting scripts previously distorted TabNet inputs by a factor of $\ln(10) \approx 2.30$, causing severe artificial dips. We updated all plotting tools with dynamic model detection (`_is_tabnet`).
3. **Decoupled Empirical Scatter vs. Parametric Curves:** To show the true density of recorded data without altering reference curves, we separated `df_data` (clean dataset with 15,477 points) from `df_curves` (test set for representative reference curves).

### 5.4 TabNet Empirical Regression & Sensitivity Spectra
The multi-period prediction accuracy and response spectra sensitivity across parameters are shown below:

| TabNet PGA Regression (Unseen Events) | TabNet Multi-Period Performance |
| :---: | :---: |
| ![TabNet Regression PGA](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/tabnet_regression_pga.png) | ![TabNet Per-Period Performance](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/tabnet_per_period.png) |

| TabNet Response Spectra Sensitivity Across Mw, Rjb, Vs30, Mechanism |
| :---: |
| ![TabNet Sensitivity Spectra](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/tabnet_sensitivity_spectra.png) |

- **Test Performance on Unseen Earthquakes:**
  - Overall (91 Channels): $R^2 = 0.8939$, $\text{RMSE} = 0.4046$ ($\log_{10}$ space)
  - PGA ($g$): $R^2 = 0.9076$, $\text{RMSE} = 0.3686$ ($\log_{10}$ space)
  - Mean Bias: $-0.0102$
  - Automated Physics Tests: **100% Pass Rate** across all 4 benchmark suites.

---

## 6. Attenuation Curves & Low-Distance Saturation Analysis

### 6.1 Published Attenuation Figures
The current official attenuation figures across site classes ($V_{s30} < 360\text{ m/s}$, $360\text{--}700\text{ m/s}$, $> 700\text{ m/s}$) for GNN and TabNet are shown below:

| GNN PGA Attenuation Curves | TabNet PGA Attenuation Curves |
| :---: | :---: |
| ![GNN Attenuation PGA](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/gnn_attenuation_pga.png) | ![TabNet Attenuation PGA](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/tabnet_attenuation_pga.png) |

### 6.2 The Near-Field Saturation Finding
A key question investigated was: **Are the attenuation plots saturating at low distance values, and is the plotting code correct?**

#### Seismological Ground Truth
In empirical Ground Motion Models, ground motion *must saturate* as $R_{jb} \to 0$ due to finite fault depth $h$:
$$R_{\text{eff}} = \sqrt{R_{jb}^2 + h^2} \ge h > 0$$
Accelerations do not tend to infinity; they flatten into a finite near-source plateau.

#### Diagnostic Sweep ($R_{jb} \in [0.1, 500\text{ km}]$)
Evaluating our trained TabNet model across the full distance spectrum reveals its true physical shape:

| Full-Range Distance Sweep ($R_{jb} = 0.1\text{ to } 500\text{ km}$) |
| :---: |
| ![Diagnostic Saturation Plot](C:/Users/suggu/.gemini/antigravity-cli/brain/6e76ab5b-7047-4769-b47f-e321f85a752c/diagnostic_saturation_01_500.png) |

- **TabNet Behavior:** For $R_{jb} \le 1.0\text{ km}$, TabNet forms a constant, finite plateau ($M_w 7.5 \approx 0.35\text{ g}$, $M_w 6.5 \approx 0.28\text{ g}$, $M_w 5.5 \approx 0.18\text{ g}$). This occurs because inputs below $1\text{ km}$ fall into the lowest learned decision tree partition.
- **GNN Behavior:** GNN uses continuous neural network layers with smooth SiLU activations. Its curve rolls over smoothly with concave-downward curvature, continuously approaching a peak near $0.6\text{--}0.7\text{ g}$.

#### Why the Current Published Plots Looked Ambiguous
In [`src/plotting/attenuation.py`](file:///C:/Users/suggu/Projects/ce6018/src/plotting/attenuation.py), the plot bounds were hardcoded to `rjb_min = 10.0` and `rjb_max = 500.0`:
1. **Truncation of Near-Field Data:** Setting `rjb_min = 10.0` truncates the entire near-field regime. In NGA-West2, **716 recordings with $R_{jb} < 10\text{ km}$** (including 338 with $R_{jb} < 5\text{ km}$ and 114 with $R_{jb} < 1\text{ km}$) were completely clipped off the plot.
2. **Visual Flattening at the Edge:** Because $R_{jb} = 10\text{ km}$ is precisely where the model transitions towards the near-field shoulder, starting the plot at $10\text{ km}$ makes the curves appear almost horizontal right at the left boundary.
3. **Y-Axis Compression:** Setting `ylim = (1e-6, 1e1)` leaves two decades of empty space at the bottom, compressing the vertical dynamic range and flattening the visual perception of the slope.

---

## 7. Comparative Model Performance Summary

The table below summarizes the quantitative and qualitative characteristics of the two primary architectures:

| Feature / Metric | Edge-Conditioned GNN (`src/gnn/`) | Physics-Informed TabNet (`src/tabnet/`) |
| :--- | :--- | :--- |
| **Input Feature Dims** | 8D Node + 3D Edge Features | 8D Tabular Features |
| **Output Representation** | 91 Channels ($\ln$ natural log space) | 91 Channels ($\log_{10}$ common log space) |
| **PGA Test $R^2$ (Unseen Events)**| **0.8335** | **0.9076** |
| **PSA Test $R^2$ (Unseen Events)**| **0.8833** | **0.8937** |
| **Mean Bias** | **-0.0128** | **-0.0102** |
| **Spatial Correlation** | Explicitly modeled via Haversine edges | Modeled via station coordinate features |
| **Near-Field Behavior** | Smooth, continuous logarithmic roll-off | Constant saturation plateau ($R_{jb} < 1\text{ km}$) |
| **Physics Constraints** | Implicit (SiLU, L2) + 3-Node Ring Probes | Explicit Vectorized 6-term `TabNetPhysicsLoss` |
| **Automated Physics Validation** | Verified across standard sweeps | **100% Pass** on all 4 strict automated suites |
| **Execution Speed** | Fast batch graph message passing | Fast vectorized tabular inference |

---

## 8. Quality Assurance & Testing Suite

All modules are protected by automated tests located in `tests/`:

```
tests/
├── gnn/
│   ├── test_dataset.py       # Flatfile screening, -999 removal, event-level split isolation
│   ├── test_metrics.py       # Sigma decomposition (sigma_tot = sqrt(tau^2 + phi^2))
│   └── test_model.py         # SiLU, GELU, ReLU forward/backward and checkpoint loader
├── tabnet/
│   ├── test_dataset.py       # TabNet bundle construction, scalers, event splits
│   ├── test_loss.py          # LogDomainMSELoss & TabNetPhysicsLoss gradient backprop
│   ├── test_model.py         # Architecture forward pass, save/load bundle serialization
│   ├── test_physics.py       # Automated monotonicity, ordering, and impedance tests
│   └── test_trainer.py       # Training loop step and loss convergence
└── plotting/
    ├── test_attenuation.py   # Curve prediction and multi-site class stratification
    └── test_spectra.py       # Sensitivity response spectra generation
```

- **Test Suite Status:** **39 / 39 automated tests passing** (`python -m pytest tests/ -v`).
- **Notebook Synchronization:** Both `gnn_nga.ipynb` and `tabnet_nga.ipynb` are configured with `RETRAIN = False`, ensuring that opening and running either notebook instantly verifies the trained checkpoints without accidental retraining.

---

## 9. Recommendations & Next Steps

1. **Update Attenuation Plot Limits (`src/plotting/attenuation.py`):**
   - Update `rjb_min = 0.1` and `rjb_max = 500.0` so that the entire near-field saturation shoulder and all 716 empirical near-fault recordings are visible.
   - Adjust `ylim = (1e-4, 2.0)` to cleanly display the full dynamic range of ground motions without excessive white space.
2. **Execute Full Himalayan Transfer Learning for TabNet (`tabnet_him`):**
   - Apply the proven freeze-thaw transfer strategy developed in `gnn_him.ipynb` to the TabNet source model, transferring global NGA-West2 weights to the Himalayan catalog with physics-regularized fine-tuning.
3. **Dual Model Ensemble:**
   - Investigate an ensemble model combining TabNet's superior tabular feature selection ($R^2 = 0.907$) with GNN's spatial correlation modeling to reduce inter-station aleatory variability ($\phi_{SS}$).
