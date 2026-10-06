# Seismic GNN Loss Functions & Physics Regularization Guide

This document provides an end-to-end, multi-level guide to the loss functions and regularization terms used in the Seismic Graph Neural Network (GNN). It covers both empirical data-fitting losses and domain-specific Physics-Informed Neural Network (PINN) regularizers, followed by an in-depth analysis of attenuation curve smoothness.

---

## 1. Executive Summary & Loss Function Hierarchy

The Seismic GNN utilizes two distinct loss regimes across its training lifecycle:

```mermaid
flowchart TD
    subgraph Stage 1: Empirical Training [Stage 1: Base GNN Training]
        A[Input Event Graph: Stations & Spatial Edges] --> B[SeismicGNN Message Passing]
        B --> C1[Readout Head 1: 106 PSA Periods]
        B --> C2[Readout Head 2: PGA]
        C1 & C2 --> D[DualMSELoss: L_data]
        D --> E[L2 Weight Decay Regularization: 1e-4]
    end

    subgraph Stage 2: Physics & Transfer Fine-Tuning [Stage 2: Anchored PINN Fine-Tuning]
        F[Empirical Regional Data Batch] --> G[L_data: DualMSELoss]
        H[Synthetic 3-Node Ring Graphs] --> I[PhysicsPINNLoss: L_phys]
        I --> I1["Distance Decay Monotonicity: L_dist"]
        I --> I2["Distance Curvature (No Hooks): L_curv"]
        I --> I3["Magnitude Scaling Monotonicity: L_mag"]
        I --> I4["Soil Impedance Amplification: L_site"]
        I --> I5["Fault Mechanism Ordering: L_fault"]
        K[Pre-trained NGA Source Weights] --> L[AnchorLoss: L_anchor]
        G & I & L --> J["L_total = L_data + λ_phys · L_phys + λ_anchor · L_anchor"]
    end
```

| Loss Component | Class / Function | Purpose | Target Variables | Mathematical Formulation |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Period PSA Loss** | [`DualMSELoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L12-L35) | Fit response spectra across periods | $\ln(\text{PSA})$ at 90 periods | $\frac{1}{B \cdot N_p} \sum (\hat{y}_{\text{psa}} - y_{\text{psa,scaled}})^2$ |
| **Peak Ground Acceleration Loss** | [`DualMSELoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L12-L35) | Fit peak acceleration | $\ln(\text{PGA})$ | $\frac{1}{B} \sum (\hat{y}_{\text{pga}} - y_{\text{pga,scaled}})^2$ |
| **Distance Decay Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) | Enforce strictly decreasing ground motion with distance | Synthetic distance grid | $\text{ReLU}(\ln Y_{i+1} - \ln Y_i + m_{\text{dist}})$ |
| **Distance Curvature Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) | Prevent upward far-field curling / hooks ($>100$ km) | Synthetic distance grid | $\text{ReLU}(\Delta^2 \ln Y)$ |
| **Magnitude Scaling Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) | Enforce strictly increasing ground motion with magnitude | Synthetic magnitude grid | $\text{ReLU}(\ln Y_{M_i} - \ln Y_{M_{i+1}} + m_{\text{mag}})$ |
| **Soil Impedance Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) | Enforce soft soil > rock amplification | Synthetic site probes | $\text{ReLU}(\ln Y_{\text{rock}} - \ln Y_{\text{soil}} + m_{\text{site}})$ |
| **Fault Mechanism Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) | Enforce Reverse $\ge$ Strike-Slip $\ge$ Normal | Synthetic mechanism probes | $\text{ReLU}(\Delta \ln Y + m_{\text{fault}})$ |
| **Backbone Anchor Loss** | [`AnchorLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L37-L61) | Penalize drift from pre-trained source representations | Backbone weights (`conv1`, `conv2`) | $\frac{1}{N_\theta}\sum \|\theta_l - \theta_{l,\text{source}}\|^2$ |
| **Weight Regularization** | `optim.Adam(weight_decay=1e-4)` | Suppress high-frequency weight wiggles | Network weight matrices | $\frac{\lambda}{2} \sum \|\mathbf{W}\|_2^2$ |

---

## 2. Level 1: Beginner Guide (Foundational Concepts)

### What is a Loss Function?
In machine learning, a **loss function** (or objective function) measures the "error" between what the neural network predicts and what was actually recorded in real earthquakes. The training process uses calculus (backpropagation and gradient descent) to adjust the network's weights so that this error becomes as small as possible.

### What are PGA and PSA?
* **PGA (Peak Ground Acceleration):** The maximum absolute acceleration recorded on a seismogram during an earthquake. This represents the immediate, sharp jolt felt at a site.
* **PSA (Pseudo-Spectral Acceleration):** Different buildings oscillate at different natural frequencies. A 1-story masonry house vibrates rapidly (short period, e.g., $T = 0.05\text{s}$), whereas a 40-story skyscraper sways slowly (long period, e.g., $T = 4.0\text{s}$). PSA represents the maximum acceleration that a single-degree-of-freedom structure with a specific natural period $T$ will experience. The model predicts PSA across **106 discrete periods** from $0.01\text{s}$ to $20\text{s}$.

### Why Use Natural Logarithmic Space ($\ln$)?
Seismic ground motion values do not follow a normal (Gaussian / bell-curve) distribution; they follow a **lognormal distribution**:
1. **Exponential Scale:** Ground shaking ranges from tiny imperceptible tremors ($0.0001\text{ g}$) to extreme shaking near faults ($> 1.5\text{ g}$). In linear space, an error of $0.1\text{ g}$ on a $0.001\text{ g}$ tremor is a 100-fold mistake, but on a $1.0\text{ g}$ record it is only a 10% error. Linear MSE would ignore small motions and obsess only over extreme records.
2. **Positivity Guarantee:** Ground acceleration cannot be negative or zero. Predicting in $\ln$-space ($\ln y$) ensures that converting back ($\exp(\hat{y})$) is always strictly positive.
3. **Variance Stabilization:** Taking the natural log makes the residual errors homoscedastic (constant variance across distances and magnitudes), matching decades of empirical seismological research (GMPEs / GMMs).

---

## 3. Level 2: Intermediate Guide (Multi-Task Empirical Loss)

### The Dual-Head Architecture
The GNN predicts both the full response spectrum ($106$ values) and PGA simultaneously. In [`src/gnn/loss.py`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py), the class [`DualMSELoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L12-L35) defines this multi-task objective:

$$\mathcal{L}_{\text{data}} = \alpha_{\text{psa}} \mathcal{L}_{\text{psa}} + \alpha_{\text{pga}} \mathcal{L}_{\text{pga}}$$

where $\alpha_{\text{psa}} = 1.0$ and $\alpha_{\text{pga}} = 1.0$.

### Why Target Normalization (Z-Score Standardization) is Crucial
Even in $\ln$-space, short-period spectral accelerations (around $T = 0.2\text{s}$) have higher numerical magnitudes and variances than very long-period accelerations ($T = 10\text{s}$). If raw $\ln$-values were used directly, gradients from short periods would dominate the optimizer.

Therefore, targets are standardized per period using training set statistics:

$$y_{\text{psa, scaled}}^{(p)} = \frac{\ln(\text{PSA}^{(p)}) - \mu_{\text{psa}}^{(p)}}{\sigma_{\text{psa}}^{(p)}}$$

$$y_{\text{pga, scaled}} = \frac{\ln(\text{PGA}) - \mu_{\text{pga}}}{\sigma_{\text{pga}}}$$

### Mathematical Definition of $\mathcal{L}_{\text{data}}$
For a mini-batch containing $N_{\text{nodes}}$ total station recordings across graphs:

$$\mathcal{L}_{\text{psa}} = \frac{1}{N_{\text{nodes}} \cdot 106} \sum_{i=1}^{N_{\text{nodes}}} \sum_{p=1}^{106} \left( \hat{y}_{\text{psa}, i, p} - y_{\text{psa, scaled}, i, p} \right)^2$$

$$\mathcal{L}_{\text{pga}} = \frac{1}{N_{\text{nodes}}} \sum_{i=1}^{N_{\text{nodes}}} \left( \hat{y}_{\text{pga}, i} - y_{\text{pga, scaled}, i} \right)^2$$

$$\mathcal{L}_{\text{data}} = 1.0 \cdot \mathcal{L}_{\text{psa}} + 1.0 \cdot \mathcal{L}_{\text{pga}}$$

Each batch loss is scaled by `batch.num_nodes` so that each individual seismic recording contributes equal weight regardless of how many stations recorded that particular earthquake.

---

### 4. Level 3: Advanced Guide (Physics-Informed PINN & Anchor Regularization)

### Why Pure Empirical Training Can Violate Physics
When a deep neural network is trained solely on empirical data points ($\mathcal{L}_{\text{data}}$), it learns patterns only where data is abundant. In data-sparse domains (e.g., large magnitudes $M_w > 7.0$ combined with specific distances or rare soil conditions) or when transferring to small regional catalogs (e.g., 588 Himalayan records):
* **Distance Anti-Decay:** Ground motion artificially increases or hooks upward at large distances ($R_{jb} > 100\text{ km}$).
* **Magnitude Crossover:** Smaller earthquakes predicting higher ground shaking than larger earthquakes.
* **Soil Inversions:** Soft soil predicting lower shaking than solid granite rock.
* **Mechanism Inversions:** Normal faults predicting higher high-frequency shaking than compressional thrust faults.
* **Catastrophic Forgetting:** Fine-tuning all 1.2M parameters on 356 training station records corrupts the general wave propagation features learned from NGA-West2.

To guarantee physical plausibility and preserve pre-trained knowledge, [`src/gnn/loss.py`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py) incorporates **Anchor Regularization** and a **5-term Vectorized Physics PINN Loss**.

---

### Term 1: Backbone Anchor Regularization ([`AnchorLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L37-L61))
Inspired by Elastic Weight Consolidation (EWC), `AnchorLoss` penalizes drift of the spatial convolution weights away from the pre-trained NGA-West2 source model weights:

$$\mathcal{L}_{\text{anchor}} = \frac{1}{N_\theta} \sum_{l \in \mathcal{M}} \|\theta_l - \theta_{l, \text{source}}\|^2$$

where $\mathcal{M} = \{\text{conv1}, \text{conv2}, \text{edge\_nn1}, \text{edge\_nn2}\}$. This anchors the deep feature extractor while allowing readout heads to adapt to regional Himalayan ground motion scaling.

---

### The Vectorized 3-Node Ring Topology Probe Mechanism
Unlike standard feedforward MLPs where synthetic feature vectors can be evaluated independently, a Graph Neural Network requires an **adjacency graph structure** (`edge_index` and `edge_attr`) to run message-passing layers ([`NNConv`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/model.py#L76-L77)).

[`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L63-L248) constructs a vectorized batch of $K$ disconnected **3-node bidirectional ring graphs**:
* **Topology:** 3 nodes per probe scenario arranged in a complete ring cycle: $0 \leftrightarrow 1$, $1 \leftrightarrow 2$, $2 \leftrightarrow 0$ (6 directed edges per scenario).
* **Edge Attributes:** Set to the global training mean edge attributes $\mathbf{e}_{\text{mean}}$, representing a typical spatial station arrangement.
* **Vectorized Pass:** All probe scenarios (distances, magnitudes, site conditions, mechanisms) are evaluated simultaneously in a single forward pass, providing a ~50× speedup compared to Python loops.

```
     Node 0 (Probe Station)
        /          \
       /   e_mean   \
      /              \
  Node 1 ------------ Node 2
 (Station B)  e_mean  (Station C)
```

---

### Term 2: Distance Decay Monotonicity Loss ($\mathcal{L}_{\text{dist}}$)
* **Seismological Law:** Geometric wave spreading and anelastic attenuation require ground motion to strictly decrease with increasing rupture distance: $\frac{\partial \ln Y}{\partial R_{jb}} \le 0$.
* **Probes:** Evaluated at $R_{jb} \in [5, 15, 30, 60, 120, 240]\text{ km}$ across $M_w \in [5.5, 6.5, 7.5]$.
* **Penalty:**
  $$\mathcal{L}_{\text{dist}} = \frac{1}{M \cdot D} \sum_{m} \sum_{i} \left[ \text{ReLU}\left(\ln\text{PSA}(R_{i+1}) - \ln\text{PSA}(R_i) + m_{\text{dist}}\right) + \text{ReLU}\left(\ln\text{PGA}(R_{i+1}) - \ln\text{PGA}(R_i) + m_{\text{dist}}\right) \right]$$

---

### Term 3: Distance Decay Curvature Loss ($\mathcal{L}_{\text{curv}}$)
* **Seismological Law:** In log-distance space, attenuation must exhibit convex curvature without upward inflection or hooks at large distances ($> 100\text{ km}$).
* **Penalty:** Probes second differences $\Delta^2 \ln Y = (\ln Y_{i+2} - \ln Y_{i+1}) - (\ln Y_{i+1} - \ln Y_i)$:
  $$\mathcal{L}_{\text{curv}} = \text{ReLU}\left( \Delta^2 \ln\text{PSA} \right) + \text{ReLU}\left( \Delta^2 \ln\text{PGA} \right)$$
  Any positive second difference (upward concave bending) is penalized, eliminating far-field curling.

---

### Term 4: Magnitude Scaling Monotonicity Loss ($\mathcal{L}_{\text{mag}}$)
* **Seismological Law:** At any fixed distance and site condition, larger rupture energy releases strictly higher ground motion: $\frac{\partial \ln Y}{\partial M_w} > 0$.
* **Probes:** Evaluated at $M_w \in [4.5, 5.2, 6.0, 6.8, 7.6]$ across distances $R_{jb} \in [15, 50]\text{ km}$.
* **Penalty:**
  $$\mathcal{L}_{\text{mag}} = \frac{1}{D \cdot M} \sum_{d} \sum_{j} \left[ \text{ReLU}\left(\ln\text{PSA}(M_j) - \ln\text{PSA}(M_{j+1}) + m_{\text{mag}}\right) + \text{ReLU}\left(\ln\text{PGA}(M_j) - \ln\text{PGA}(M_{j+1}) + m_{\text{mag}}\right) \right]$$

---

### Term 5: Soil Impedance Amplification Loss ($\mathcal{L}_{\text{site}}$)
* **Seismological Law:** Softer soils have lower acoustic shear wave impedance ($I = \rho V_s$), trapping seismic wave energy and amplifying ground shaking:
  $$\text{PSA}(V_{s30}=150) > \text{PSA}(V_{s30}=360) > \text{PSA}(V_{s30}=760) > \text{PSA}(V_{s30}=1100)$$
* **Penalty:**
  $$\mathcal{L}_{\text{site}} = \sum_{k} \left[ \text{ReLU}\left(\ln\text{PSA}(V_{k+1}) - \ln\text{PSA}(V_k) + m_{\text{site}}\right) + \text{ReLU}\left(\ln\text{PGA}(V_{k+1}) - \ln\text{PGA}(V_k) + m_{\text{site}}\right) \right]$$

---

### Term 6: Fault Mechanism Ordering Loss ($\mathcal{L}_{\text{fault}}$)
* **Seismological Law:** Compressional tectonic regimes have higher dynamic stress drops and hanging-wall effects than extensional regimes:
  $$\text{PSA}_{\text{Reverse}} \ge \text{PSA}_{\text{Strike-Slip}} \ge \text{PSA}_{\text{Normal}}$$
* **Penalty:**
  $$\text{diff}_{f1} = \ln Y_{\text{SS}} - \ln Y_{\text{RS}} + m_{\text{fault}}, \quad \text{diff}_{f2} = \ln Y_{\text{NM}} - \ln Y_{\text{SS}} + m_{\text{fault}}$$
  $$\mathcal{L}_{\text{fault}} = \text{ReLU}(\text{diff}_{f1}) + \text{ReLU}(\text{diff}_{f2})$$

---

### Combined Total Objective in Fine-Tuning
During Stage 2 fine-tuning, the network updates its weights using:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DualMSE}} + (\lambda_{\text{phys}} \cdot \mathcal{L}_{\text{PINN}}) + (\lambda_{\text{anchor}} \cdot \mathcal{L}_{\text{anchor}})$$

where $\lambda_{\text{phys}} = 0.20$, $\lambda_{\text{anchor}} = 2.0$, and:
$$\mathcal{L}_{\text{PINN}} = w_{\text{dist}} \left( \mathcal{L}_{\text{dist}} + 0.5 \mathcal{L}_{\text{curv}} \right) + w_{\text{mag}} \mathcal{L}_{\text{mag}} + w_{\text{site}} \mathcal{L}_{\text{site}} + w_{\text{fault}} \mathcal{L}_{\text{fault}}$$

---

## 5. Level 4: Attenuation Curve Smoothness & Regularization Analysis

### Explicit vs. Implicit Regularization in the Seismic GNN
In earlier versions of the GNN, attenuation smoothness relied solely on implicit network properties ($L_2$ weight decay, mean neighborhood reduction, and logarithmic input features). While effective on the massive NGA-West2 dataset, fine-tuning on the small regional Himalayan catalog (356 training station records) exposed limitations: without explicit constraints, the unanchored model developed far-field anti-decay hooks beyond 100 km.

The current Seismic GNN solves this definitively by combining **explicit mathematical penalties** with **implicit regularizers**:

1. **Explicit Monotonicity and Curvature Penalties ($\mathcal{L}_{\text{dist}}, \mathcal{L}_{\text{curv}}$):**
   Active during Stage 2 fine-tuning, these terms penalize any positive distance slope ($\frac{\partial Y}{\partial R_{jb}} > 0$) or upward curvature ($\Delta^2 \ln Y > 0$), strictly eliminating far-field hooks out to 300 km.

2. **Elastic Backbone Anchoring ($\mathcal{L}_{\text{anchor}}$):**
   Bounds spatial convolution drift ($\|\theta - \theta_{\text{source}}\|^2$), retaining the smooth wave propagation manifold learned from 21,540 global NGA-West2 records.

3. **$L_2$ Weight Decay (Tikhonov Regularization):**
   Weight decay ($10^{-4}$ on readout heads, $10^{-3}$ on backbone) limits the network's Lipschitz constant, preventing high-frequency local oscillations.

4. **Spatial Graph Aggregation Low-Pass Filtering (`aggr='mean'`):**
   Neighborhood averaging over $k=4$ nearest stations acts as a spatial low-pass filter, maintaining spatial continuity across neighboring sites.

5. **Empirical Median Site Condition Evaluation:**
   Parametric evaluation curves are dynamically evaluated at the median $V_{s30}$ of the actual records within each site bin, ensuring that theoretical curves align with observed acoustic impedance scatter.

---

## 6. Future Extension: How to Add Explicit Attenuation Curve Smoothing to GNN

If explicit mathematical smoothing is desired in future iterations, it can be added to [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py) by evaluating synthetic distance ladders.

### Mathematical Formulation
Define an ascending distance ladder $R^{(1)} < R^{(2)} < \dots < R^{(K)}$ (e.g., $K=8$ points from $1\text{ km}$ to $200\text{ km}$):

1. **Distance Monotonicity Penalty:**
   $$\mathcal{L}_{\text{monotonic}} = \sum_{k=1}^{K-1} \text{ReLU}\left( \ln\text{PSA}(R^{(k+1)}) - \ln\text{PSA}(R^{(k)}) \right)^2$$
   *Forces shaking to strictly decrease as distance increases.*

2. **Log-Log Convexity Penalty:**
   $$\Delta^2 y_k = \frac{\ln y_{k+2} - \ln y_{k+1}}{\ln R_{k+2} - \ln R_{k+1}} - \frac{\ln y_{k+1} - \ln y_k}{\ln R_{k+1} - \ln R_k}$$
   $$\mathcal{L}_{\text{convex}} = \sum_{k=1}^{K-2} \text{ReLU}\left( -\Delta^2 y_k \right)^2$$
   *Forces the attenuation curve to be convex (flatten out at large distances) in log-log space.*

This would combine with the existing soil and fault regularizers to form a complete 4-term physics objective:
$$\mathcal{L}_{\text{phys}} = \mathcal{L}_{\text{soil}} + \mathcal{L}_{\text{fault}} + \beta_1 \mathcal{L}_{\text{monotonic}} + \beta_2 \mathcal{L}_{\text{convex}}$$
