# Physics-Informed (PINN) Calibration Guide

> **Superseded (v2, Dec 2026).** This page documents the v1 implementation. The physics penalty is now the shared, zero-margin GMM rule set in [docs/comparison/physics_constraints.md](../comparison/physics_constraints.md) (no fault-ordering constraint), and attenuation plots come from `src/plotting/comparison.py`. Kept for history.


This document details the seismological physics constraints and synthetic probing mechanics implemented in [`src/gnn/loss.py`](../../src/gnn/loss.py) and [`src/gnn/trainer.py`](../../src/gnn/trainer.py).

---

## 1. Why Physics-Informed Regularization is Necessary

Pure data-driven neural networks can fit empirical datasets with high $R^2$, yet learn unphysical local artifacts in data-sparse regions:
* Inverse soil amplification: Hard rock predicting higher shaking than soft soil due to local noise.
* Mechanism inversions: Normal faults predicting greater shaking than Reverse/thrust faults.
* Spectral crossing: Inconsistent period-to-period scaling.

To eliminate these unphysical behaviors without compromising empirical accuracy, `PhysicsPINNLoss` regularizes the network during fine-tuning.

---

## 2. The 3-Node Ring Topology Probe Mechanism

Because GNNs operate on graphs rather than isolated vectors, probing synthetic scenarios requires a minimal valid graph topology. 
`PhysicsPINNLoss` uses a **3-node bidirectional ring topology**:
* **Nodes:** 3 stations assigned identical synthetic source scenarios ($M_w, R_{jb}$).
* **Edges:** Complete bidirectional cycle ($0 \leftrightarrow 1$, $1 \leftrightarrow 2$, $2 \leftrightarrow 0$).
* **Edge Attributes:** Initialized to the dataset mean edge attributes ($\mathbf{e}_{\text{mean}}$).

This allows the forward pass `model(x_synthetic, ring_edge_index, e_mean)` to execute clean message passing on controlled physical scenarios.

---

## 3. Physical Constraints Enforced

In the fully enhanced, vectorized PINN implementation ([`src/gnn/loss.py`](../../src/gnn/loss.py#L63-L248)), five core seismological laws are enforced simultaneously:

### A. Distance Decay Monotonicity & Far-Field Curvature
Seismic waves attenuate geometrically and anelastically with distance ($\frac{\partial \ln Y}{\partial R_{jb}} \le 0$):
* **Decay Penalty:** Evaluated across $R_{jb} \in [5, 15, 30, 60, 120, 240]\text{ km}$ at multiple magnitudes ($M_w \in [5.5, 6.5, 7.5]$):
  $$\mathcal{L}_{\text{dist}} = \text{ReLU}\left( \ln Y(R_{i+1}) - \ln Y(R_i) + m_{\text{dist}} \right)$$
* **Curvature Penalty:** In log-distance space, ground motion decay must be convex without upward curling or hooks in the far field ($> 100\text{ km}$):
  $$\Delta^2 \ln Y = (\ln Y_{i+2} - \ln Y_{i+1}) - (\ln Y_{i+1} - \ln Y_i)$$
  $$\mathcal{L}_{\text{curv}} = \text{ReLU}\left( \Delta^2 \ln Y \right)$$

### B. Magnitude Scaling Monotonicity
Larger ruptures release strictly greater seismic energy ($\frac{\partial \ln Y}{\partial M_w} > 0$):
* Evaluated across $M_w \in [4.5, 5.2, 6.0, 6.8, 7.6]$ at $R_{jb} \in [15, 50]\text{ km}$:
  $$\mathcal{L}_{\text{mag}} = \text{ReLU}\left( \ln Y(M_j) - \ln Y(M_{j+1}) + m_{\text{mag}} \right)$$

### C. Soil Site Amplification Constraints
Softer soils amplify ground motions relative to competent rock due to lower acoustic shear wave impedance:
$$\text{PSA}(V_{s30}=150) > \text{PSA}(V_{s30}=360) > \text{PSA}(V_{s30}=760) > \text{PSA}(V_{s30}=1100)$$
* **Penalty Function:**
  $$\mathcal{L}_{\text{site}} = \sum_k \text{ReLU}\left( \ln Y(V_{k+1}) - \ln Y(V_k) + m_{\text{site}} \right)$$

### D. Fault Mechanism Ordering Constraints
Due to differing tectonic stress regimes, Reverse/Thrust faulting generates higher high-frequency ground motions than Strike-Slip, which exceeds Normal faulting:
$$\text{PSA}_{\text{Reverse}} \ge \text{PSA}_{\text{Strike-Slip}} \ge \text{PSA}_{\text{Normal}}$$
* **Penalty Function:**
  $$\mathcal{L}_{\text{fault}} = \text{ReLU}\left( \ln Y_{\text{SS}} - \ln Y_{\text{RS}} + m_{\text{fault}} \right) + \text{ReLU}\left( \ln Y_{\text{NM}} - \ln Y_{\text{SS}} + m_{\text{fault}} \right)$$

---

## 4. Elastic Backbone Anchoring ([`AnchorLoss`](../../src/gnn/loss.py#L37-L61))

When transferring to small regional catalogs (such as 588 Himalayan records), unconstrained backbone fine-tuning causes catastrophic forgetting. `AnchorLoss` bounds parameter drift from the pre-trained NGA-West2 source model weights:
$$\mathcal{L}_{\text{anchor}} = \frac{1}{N_\theta} \sum_{l \in \{\text{conv1, conv2, edge\_nn1, edge\_nn2}\}} \|\theta_l - \theta_{l, \text{source}}\|^2$$

---

## 5. Combined Fine-Tuning Objective

During Stage 2 fine-tuning, the total objective optimizes:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DualMSE}} + (\lambda_{\text{phys}} \cdot \mathcal{L}_{\text{PINN}}) + (\lambda_{\text{anchor}} \cdot \mathcal{L}_{\text{anchor}})$$
where $\lambda_{\text{phys}} = 0.20$ and $\lambda_{\text{anchor}} = 2.0$.

For mathematical derivations, weight schedules, and smoothness analysis, refer to [loss_functions.md](loss_functions.md) and [transfer_learning.md](transfer_learning.md).
