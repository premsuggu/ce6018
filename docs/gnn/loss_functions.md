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

    subgraph Stage 2: Physics Fine-Tuning [Stage 2: PINN Fine-Tuning]
        F[Empirical Data Batch] --> G[L_data: DualMSELoss]
        H[Synthetic 3-Node Ring Graphs] --> I[PhysicsPINNLoss: L_phys]
        I --> I1[Soil Amplification Loss: L_soil]
        I --> I2[Fault Mechanism Loss: L_fault]
        G & I --> J["L_total = L_data + α · L_phys  (α = 5.0)"]
    end
```

| Loss Component | Class / Function | Purpose | Target Variables | Mathematical Formulation |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Period PSA Loss** | [`DualMSELoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L12-L35) | Fit response spectra across periods | $\ln(\text{PSA})$ at 106 periods | $\frac{1}{B \cdot N_p} \sum (\hat{y}_{\text{psa}} - y_{\text{psa,scaled}})^2$ |
| **Peak Ground Acceleration Loss** | [`DualMSELoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L12-L35) | Fit peak acceleration | $\ln(\text{PGA})$ | $\frac{1}{B} \sum (\hat{y}_{\text{pga}} - y_{\text{pga,scaled}})^2$ |
| **Soil Impedance Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L37-L150) | Enforce soft soil > rock amplification | Extrapolation synthetic probes | $\text{ReLU}(\Delta \ln\text{PSA} + m_v) \cdot \mathbf{w}_{\text{period}}$ |
| **Fault Mechanism Loss** | [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L37-L150) | Enforce Reverse > Strike-Slip > Normal | Extrapolation synthetic probes | $\text{ReLU}(\Delta \ln\text{PSA} + m_f) \cdot \mathbf{w}_{\text{short}}$ |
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

## 4. Level 3: Advanced Guide (Physics-Informed PINN Regularization)

### Why Pure Empirical Training Can Violate Physics
When a deep neural network is trained solely on data points ($\mathcal{L}_{\text{data}}$), it learns patterns only where data is abundant. In data-sparse domains (e.g., large magnitudes $M_w > 7.0$ combined with specific distances or rare soil conditions), empirical fitting can produce unphysical artifacts:
* **Soil Inversions:** Soft soil predicting lower shaking than solid granite rock.
* **Mechanism Inversions:** Normal faults predicting higher high-frequency shaking than compressional thrust faults.

To prevent this, the [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L37-L150) class enforces physical boundary conditions during fine-tuning ([`finetune_pinn`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/trainer.py#L146-L203)).

### The 3-Node Ring Topology Probe Mechanism
Unlike standard feedforward networks (MLPs) where synthetic vectors can be evaluated independently, a Graph Neural Network requires an **adjacency graph structure** (`edge_index` and `edge_attr`) to run message-passing layers ([`NNConv`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/model.py#L57-L59)).

To probe the model's physics, [`PhysicsPINNLoss`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py#L64-L70) defines an isolated **3-node bidirectional ring graph**:
* **Topology:** 3 nodes in a complete ring cycle: $0 \leftrightarrow 1$, $1 \leftrightarrow 2$, $2 \leftrightarrow 0$ (6 directed edges).
* **Edge Attributes:** Set to the global dataset mean edge attributes $\mathbf{e}_{\text{mean}}$ (zero standard deviations in normalized space), representing a typical spatial station arrangement.
* **Sampling Domain:** At each step, $N_{\text{syn}} = 16$ synthetic scenarios are drawn from extrapolation zones:
  $$R_{jb} \sim \mathcal{U}(15.0, 30.0)\text{ km}, \quad M_w \sim \mathcal{U}(6.5, 7.5)$$

```
     Node 0 (Station A)
       /          \
      /   e_mean   \
     /              \
 Node 1 ------------ Node 2
(Station B)  e_mean  (Station C)
```

### Physics Term 1: Soil Site Impedance & Amplification Loss
* **Seismological Law:** Seismic shear waves travel through deep bedrock ($V_s \ge 1160\text{ m/s}$) into near-surface layers. When waves encounter softer soil ($V_{s30} = 120\text{ m/s}$), acoustic impedance decreases, trapping wave energy and causing resonance amplification:
  $$\text{PSA}(V_{s30}=120) > \text{PSA}(V_{s30}=760) + m_{v1}$$
  $$\text{PSA}(V_{s30}=760) > \text{PSA}(V_{s30}=1160) + m_{v2}$$
* **Mathematical Penalty Formulation:**
  Using the hinge-loss activation $\text{ReLU}(u) = \max(0, u)$:
  $$\text{diff}_{v1} = \ln\text{PSA}_{760} - \ln\text{PSA}_{120} + m_{v1} \quad (m_{v1} = 0.01)$$
  $$\text{diff}_{v2} = \ln\text{PSA}_{1160} - \ln\text{PSA}_{760} + m_{v2} \quad (m_{v2} = 0.005)$$
  $$\mathcal{L}_{\text{soil}} = \frac{1}{N_{\text{periods}}} \sum_{p=1}^{N_{\text{periods}}} \left( \text{ReLU}(\text{diff}_{v1, p}) \cdot w_{\text{period}, p} + \text{ReLU}(\text{diff}_{v2, p}) \cdot w_{\text{period}, p} \right)$$
* **Period Weighting ($\mathbf{w}_{\text{period}}$):**
  Soil amplification is strongest at intermediate and long periods ($T \ge 0.5\text{s}$) where soil resonance periods lie:
  $$\mathbf{w}_{\text{period}} = \text{linspace}(0.1, 1.0, 106)$$
  This applies up to **10× higher penalty** at long periods compared to short periods.

### Physics Term 2: Fault Mechanism Ordering Loss
* **Seismological Law:** Under tectonic plate motion:
  1. **Reverse/Thrust (RS):** Compressive stress regimes generate higher dynamic stress drops, hanging-wall effects, and strong high-frequency radiation.
  2. **Strike-Slip (SS):** Lateral shearing exhibits moderate stress drops.
  3. **Normal (NM):** Extensional regimes release tectonic tension, typically generating lower high-frequency ground motions.
  4. **Undetermined (UN):** Unclassified events.
  Therefore: $\text{PSA}_{\text{RS}} > \text{PSA}_{\text{SS}} > \text{PSA}_{\text{NM}} > \text{PSA}_{\text{UN}}$.
* **Mathematical Penalty Formulation:**
  With margin $m_f = 0.15$:
  $$\text{diff}_{f1} = \ln\text{PSA}_{\text{SS}} - \ln\text{PSA}_{\text{RS}} + m_f$$
  $$\text{diff}_{f2} = \ln\text{PSA}_{\text{NM}} - \ln\text{PSA}_{\text{SS}} + m_f$$
  $$\text{diff}_{f3} = \ln\text{PSA}_{\text{UN}} - \ln\text{PSA}_{\text{NM}} + m_f$$
  $$\mathcal{L}_{\text{fault}} = \frac{1}{N_{\text{periods}}} \sum_{p=1}^{N_{\text{periods}}} \left( \text{ReLU}(\text{diff}_{f1, p}) + \text{ReLU}(\text{diff}_{f2, p}) + \text{ReLU}(\text{diff}_{f3, p}) \right) \cdot w_{\text{short}, p}$$
* **Period Weighting ($\mathbf{w}_{\text{short}}$):**
  Fault stress drop differences dominate at high frequencies / short periods ($T \le 0.2\text{s}$):
  $$\mathbf{w}_{\text{short}} = \text{linspace}(3.0, 0.5, 106)$$
  This applies up to **6× higher penalty** at short periods ($3.0$) than at long periods ($0.5$).

### Total Hybrid Objective in Fine-Tuning
During fine-tuning, the network updates its weights using:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \alpha \cdot \mathcal{L}_{\text{phys}} \quad \text{where } \alpha = 5.0$$

---

## 5. Level 4: Attenuation Curve Smoothness & Regularization Analysis

### Does the GNN Have an Explicit Curve-Smoothing Regularization Term?
**No.** In the current GNN codebase ([`src/gnn/loss.py`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/loss.py)), there is **no explicit mathematical penalty term** for attenuation curve roughness, monotonicity ($\frac{\partial y}{\partial R} \le 0$), or curvature convexity ($\frac{\partial^2 y}{\partial (\ln R)^2} \ge 0$).

### Comparison: TabNet vs. Seismic GNN
In the legacy TabNet model ([`docs/legacy_docs/physics_finetuning_guide.md`](file:///C:/Users/suggu/Projects/ce6018/docs/legacy_docs/physics_finetuning_guide.md)), attenuation smoothness was enforced explicitly via finite-difference penalties:

$$\mathcal{L}_{\text{decay}}^{\text{TabNet}} = \sum_i \text{ReLU}\left( y(R_{i+1}) - y(R_i) \right)^2 \quad (\text{penalized if shaking increased with distance})$$

$$\mathcal{L}_{\text{convex}}^{\text{TabNet}} = \sum_i \text{ReLU}\left( -\Delta^2 y \right)^2 \quad (\text{penalized if log-log curve bowed concavely})$$

In the Seismic GNN, `PhysicsPINNLoss` focuses strictly on **cross-scenario ordering** (soil impedance and fault mechanism) rather than distance derivatives.

### Why Are the GNN Attenuation Curves Naturally Smooth?
Even without an explicit derivative penalty, the GNN generates exceptionally smooth, non-oscillating attenuation curves. This smoothness emerges from **four implicit regularization mechanisms**:

1. **$L_2$ Weight Decay (Tikhonov Regularization):**
   In [`src/gnn/trainer.py`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/trainer.py#L47), the Adam optimizer is configured with:
   $$\text{weight\_decay} = 10^{-4}$$
   This adds an implicit penalty $\frac{\lambda}{2} \sum \|\mathbf{W}\|_2^2$ to the loss. By shrinking weight magnitudes, weight decay strictly bounds the network's **Lipschitz constant** ($L = \sup \|\nabla_x f(x)\|$), mathematically preventing rapid local wiggles or high-frequency oscillations.

2. **Spatial Graph Aggregation Low-Pass Filtering (`aggr='mean'`):**
   In [`src/gnn/model.py`](file:///C:/Users/suggu/Projects/ce6018/src/gnn/model.py#L57-L58), each `NNConv` message-passing layer aggregates messages from neighbor stations using mean reduction:
   $$h_i^{(l+1)} = \text{ReLU}\left( \Theta_{\text{root}} h_i^{(l)} + \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} \mathbf{M}(e_{ij}) h_j^{(l)} \right)$$
   Neighborhood averaging acts as a **spatial low-pass filter**, attenuating local noise across stations and enforcing spatial continuity.

3. **Dual Logarithmic Input Engineering:**
   The 8D node features provide both linear and natural log representations:
   $$\mathbf{x} = \left[ R_{jb}, \ln(R_{jb}), V_{s30}, \ln(V_{s30}), M_w, \text{fault}_{\text{SS}}, \text{fault}_{\text{RS}}, \text{fault}_{\text{NM}} \right]$$
   Because seismic geometric wave spreading decays as $\sim 1/R$ (which is strictly linear in $\ln R$), providing $\ln(R_{jb})$ allows the network's linear layers to represent natural attenuation decay without having to synthesize steep non-linear polynomial activations.

4. **Continuous Piecewise-Linear Activations (`ReLU`):**
   The Edge MLPs and convolution layers use `ReLU` activations followed by linear readout projections. Unlike high-degree polynomials or radial basis functions (RBFs) which can produce Runge's phenomenon (wild edge oscillations), piecewise linear layers maintain monotonic trends across wide distance intervals.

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
