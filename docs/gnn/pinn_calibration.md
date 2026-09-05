# Physics-Informed (PINN) Calibration Guide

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

### A. Soil Site Amplification Constraints
Softer soils amplify ground motions relative to competent rock:
$$\text{PSA}(V_{s30}=120\text{ m/s}) > \text{PSA}(V_{s30}=760\text{ m/s}) + \text{margin}_{v1}$$
$$\text{PSA}(V_{s30}=760\text{ m/s}) > \text{PSA}(V_{s30}=1160\text{ m/s}) + \text{margin}_{v2}$$

* **Penalty Function:**
  $$\mathcal{L}_{v1} = \text{ReLU}\left( \ln\text{PSA}_{760} - \ln\text{PSA}_{120} + \text{margin}_{v1} \right) \cdot \mathbf{w}_{\text{period}}$$
  $$\mathcal{L}_{v2} = \text{ReLU}\left( \ln\text{PSA}_{1160} - \ln\text{PSA}_{760} + \text{margin}_{v2} \right) \cdot \mathbf{w}_{\text{period}}$$
* **Period Weighting:** Soil amplification is especially prominent at moderate to long periods; weights ramp linearly: $\mathbf{w}_{\text{period}} = \text{linspace}(0.1, 1.0, N_{\text{periods}})$.

### B. Fault Mechanism Ordering Constraints
Due to differing tectonic stress regimes, Reverse/Thrust faulting generally generates higher high-frequency ground motions than Strike-Slip, which in turn generates higher ground motions than Normal faulting:
$$\text{PSA}_{\text{Reverse}} > \text{PSA}_{\text{Strike-Slip}} + \text{margin}_{f}$$
$$\text{PSA}_{\text{Strike-Slip}} > \text{PSA}_{\text{Normal}} + \text{margin}_{f}$$

* **Penalty Function:**
  $$\mathcal{L}_{f} = \left[ \text{ReLU}\left( \ln\text{PSA}_{\text{SS}} - \ln\text{PSA}_{\text{RS}} + m_f \right) + \text{ReLU}\left( \ln\text{PSA}_{\text{NM}} - \ln\text{PSA}_{\text{SS}} + m_f \right) \right] \cdot \mathbf{w}_{\text{short}}$$
* **Period Weighting:** Mechanism effects are strongest at short periods; weights ramp from $3.0$ down to $0.5$: $\mathbf{w}_{\text{short}} = \text{linspace}(3.0, 0.5, N_{\text{periods}})$.

---

## 4. Fine-Tuning Execution (`finetune_pinn`)

During fine-tuning, the objective function combines empirical data fitting with the physics penalty:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \alpha \mathcal{L}_{\text{phys}}$$

* $\mathcal{L}_{\text{data}} = \text{MSE}(\hat{y}_{\text{psa}}, y_{\text{psa}}) + \text{MSE}(\hat{y}_{\text{pga}}, y_{\text{pga}})$
* $\alpha$: Regularization strength (typically $\alpha = 5.0$).
* Optimizer: Adam ($lr = 5 \times 10^{-4}$, weight decay $= 1 \times 10^{-4}$) for 20 epochs.
