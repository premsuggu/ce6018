# Physics-Informed Regularization in TabNet

This document details the mathematical formulations, physical rationales, and PyTorch autograd implementation of the physics-informed loss function in [`src/tabnet/loss.py`](../../src/tabnet/loss.py).

---

## 1. Overview & Motivation

Purely data-driven neural networks trained on observational earthquake catalogs often suffer from non-physical pathologies when extrapolating to under-sampled domains (e.g., massive magnitude near-source events or far-field regional distances):
- **Far-field hooks:** The predicted ground motion turns upwards at large distances instead of decaying.
- **Magnitude crossover:** A smaller magnitude event produces higher predicted spectral accelerations than a larger event under identical site and distance conditions.
- **Inverted soil amplification:** Stiff rock sites are predicted to shake more vigorously than soft soil deposits.
- **Mechanism inversions:** Normal faulting is erroneously predicted to generate stronger ground motions than reverse faulting.

To prevent these artifacts, [`TabNetPhysicsLoss`](../../src/tabnet/loss.py) evaluates a comprehensive suite of **vectorized synthetic probes** at each training iteration, penalizing physical violations via continuous one-sided hinge losses ($\text{ReLU}$).

The total optimization objective is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}} \mathcal{L}_{\text{phys}} + \lambda_{\text{smooth}} \mathcal{L}_{\text{smooth}}$$
where $\lambda_{\text{phys}}$ is dynamically scheduled across training stages ($\lambda_{\text{phys}}=1.0$ in Stage 1 base training, $\lambda_{\text{phys}}=3.5$ in Stage 2 fine-tuning), balancing empirical data fidelity with strict physical monotonicity.

---

## 2. Empirical Data Loss: LogDomainMSELoss

The empirical loss measures mean squared error in the normalized $\log_{10}$ space across all 91 output channels:
$$\mathcal{L}_{\text{data}} = \frac{1}{B \cdot K} \sum_{b=1}^{B} \sum_{k=1}^{K} \left( y_{\text{norm}, b, k} - \hat{y}_{\text{norm}, b, k} \right)^2$$
where $B$ is the batch size and $K = 91$ (1 PGA + 90 PSA periods).

---

## 3. Vectorized Synthetic Probing Formulations

Rather than evaluating symbolic derivatives $\frac{\partial \hat{y}}{\partial x}$ (which can be discontinuous across Sparsemax decision boundaries), the model generates synthetic input batches covering key physical regimes.

The output predictions are un-normalized back into physical $\log_{10}(\text{PSA})$ space:
$$\hat{\mathbf{y}}_{\text{phys}} = \hat{\mathbf{y}}_{\text{probe, norm}} \odot \boldsymbol{\sigma}_Y + \boldsymbol{\mu}_Y$$

### 3.1 Dense Multi-Condition Distance Decay Monotonicity ($\mathcal{L}_{\text{dist}}$)
**Physical Principle:** As distance from the fault rupture increases, ground motion amplitude must strictly decrease due to geometric spreading and anelastic attenuation across all magnitudes, site conditions, and faulting mechanisms.

A dense logarithmic distance ladder ($N_d = 25$ points, $R_{jb} \in [1.0, 500.0]\text{ km}$) is evaluated combinatorially across:
- **Magnitudes:** $M_w \in \{5.2, 6.0, 6.8, 7.6\}$
- **Site Classes:** $V_{s30} \in \{180, 270, 480, 760, 1100\}\text{ m/s}$
- **Fault Mechanisms:** Strike-Slip, Reverse, Normal, and empirical regional mixture ($[0.65, 0.32, 0.03]$)

$$\mathcal{L}_{\text{dist}} = \frac{1}{N_{\text{conditions}} \cdot (N_d - 1) \cdot K} \sum_{c} \sum_{i=1}^{N_d - 1} \sum_{k=1}^K \text{ReLU}\left( \hat{y}_{\text{phys}}(R_{i+1}, c)_k - \hat{y}_{\text{phys}}(R_i, c)_k + \delta_{\text{dist}} \right)$$
where $\delta_{\text{dist}} = 0.002$. Strict one-sided positive slope suppression prevents intermediate dips and eliminates the need for conflicting second-difference penalties.

### 3.2 Magnitude Scaling Monotonicity ($\mathcal{L}_{\text{mag}}$)
**Physical Principle:** At any fixed distance and site condition, larger magnitude earthquakes release greater seismic energy, requiring ground motions to increase monotonically with $M_w$:
$$\mathcal{L}_{\text{mag}} = \frac{1}{N_{\text{dist}} \cdot (N_m - 1) \cdot K} \sum_{d} \sum_{j=1}^{N_m - 1} \sum_{k=1}^K \text{ReLU}\left( \hat{y}_{\text{phys}}(R_d, M_j)_k - \hat{y}_{\text{phys}}(R_d, M_{j+1})_k + \delta_{\text{mag}} \right)$$
evaluated over $M_w \in [4.5, 8.0]$ ($N_m = 15$ points) across distances $R_{jb} \in \{2, 10, 30, 80, 150\}\text{ km}$ and site classes $V_{s30} \in \{270, 760\}\text{ m/s}$, with margin $\delta_{\text{mag}} = 0.015$.

### 3.3 Near-Field Pairwise Magnitude Ordering ($\mathcal{L}_{\text{near}}$)
**Physical Principle:** In the near field ($R_{jb} \in \{1.5, 3.0, 7.0, 15.0\}\text{ km}$), larger magnitude events must exceed smaller magnitude events by at least a safety margin $\delta_{\text{near}} = 0.025$:
$$\mathcal{L}_{\text{near}} = \frac{1}{N_{\text{pairs}} \cdot K} \sum_{(M_A, M_B)} \sum_{k=1}^K \text{ReLU}\left( \hat{y}_{\text{phys}}(R_{\text{near}}, M_A)_k - \hat{y}_{\text{phys}}(R_{\text{near}}, M_B)_k + \delta_{\text{near}} \right)$$
for pairs $(M_A, M_B) \in \{(5.5, 6.5), (6.5, 7.5)\}$.

### 3.4 Dense Soil Site Amplification Ordering ($\mathcal{L}_{\text{soil}}$)
**Physical Principle:** Under linear and moderately non-linear response, softer soils (lower $V_{s30}$) amplify seismic ground motions relative to stiff rock / engineering bedrock (higher $V_{s30}$) across all periods:
$$V_{s30} \in [150, 250, 360, 500, 760, 1100, 1500]\text{ m/s}$$
Evaluated across 3 magnitudes ($M_w \in \{5.5, 6.5, 7.5\}$) and 6 distance stations ($R_{jb} \in \{5, 15, 30, 60, 120, 250\}\text{ km}$):
$$\mathcal{L}_{\text{soil}} = \frac{1}{N_c \cdot (N_s - 1) \cdot K} \sum_{c} \sum_{s=1}^{N_s - 1} \sum_{k=1}^K \text{ReLU}\left( \hat{y}_{\text{phys}}(V_{s+1}, c)_k - \hat{y}_{\text{phys}}(V_s, c)_k + \delta_{\text{soil}} \right)$$
with margin $\delta_{\text{soil}} = 0.005$ and linear hinge penalty to guarantee non-vanishing gradients across all site conditions.

### 3.5 Fault Mechanism Ordering ($\mathcal{L}_{\text{fault}}$)
**Physical Principle:** Reverse/thrust faults ($RS$) concentrate compressive tectonic stress and consistently exhibit higher ground motions than Strike-Slip ($SS$), which in turn exceed Normal faulting ($NM$):
$$\hat{y}_{RS} \ge \hat{y}_{SS} \ge \hat{y}_{NM}$$
$$\mathcal{L}_{\text{fault}} = \frac{1}{K} \sum_{k=1}^K \left[ \text{ReLU}\left( \hat{y}_{SS, k} - \hat{y}_{RS, k} + \delta_{\text{fault}} \right) + \text{ReLU}\left( \hat{y}_{NM, k} - \hat{y}_{SS, k} + \delta_{\text{fault}} \right) \right]$$
with margin $\delta_{\text{fault}} = 0.02$.

### 3.6 Spectral Smoothness Regularization ($\mathcal{L}_{\text{smooth}}$)
**Physical Principle:** Response spectra across log-frequency must form smooth broadband envelopes reflecting natural single-degree-of-freedom oscillator dynamics, penalizing jagged high-frequency inter-period fluctuations:
$$\mathcal{L}_{\text{smooth}} = \frac{1}{B \cdot (K_{\text{psa}} - 2)} \sum_{b=1}^B \sum_{k=1}^{K_{\text{psa}} - 2} \left( \hat{y}_{b, k+2} - 2\hat{y}_{b, k+1} + \hat{y}_{b, k} \right)^2$$

---

## 4. Total Physics Loss Weighting

The composite physics regularizer is computed as:
$$\mathcal{L}_{\text{phys}} = w_{\text{dist}} \mathcal{L}_{\text{dist}} + w_{\text{mag}} \mathcal{L}_{\text{mag}} + w_{\text{near}} \mathcal{L}_{\text{near}} + w_{\text{soil}} \mathcal{L}_{\text{soil}} + w_{\text{fault}} \mathcal{L}_{\text{fault}} + w_{\text{smooth}} \mathcal{L}_{\text{smooth}}$$
with calibrated weights:
$$\mathbf{w} = [w_{\text{dist}}=3.5, \, w_{\text{mag}}=3.0, \, w_{\text{near}}=3.0, \, w_{\text{soil}}=3.0, \, w_{\text{fault}}=2.5, \, w_{\text{smooth}}=0.5, \, w_{\text{curv}}=0.0]$$

---

## 5. Architectural Breakthrough: Ghost BatchNorm in `eval()` Mode

A fundamental challenge when applying synthetic probing to TabNet is its use of `BatchNorm1d` / `GhostBatchNorm`.

### The Problem
During normal training (`network.train()`), batch normalization computes batch statistics $(\mu_{\text{batch}}, \sigma^2_{\text{batch}})$ from the forward batch. When synthetic probes are passed:
1. Probe batch sizes vary depending on the constraint (e.g., $N=4$ for soil, $N=3$ for fault mechanisms). If a probe batch has size $1$, PyTorch throws:
   `ValueError: Expected more than 1 value per channel, got input size torch.Size([1, ...])`.
2. Even with larger probe batches, the non-uniform synthetic distribution would pollute the running statistics $(\mu_{\text{running}}, \sigma^2_{\text{running}})$ calibrated for real earthquake empirical data.

### The Solution: Autograd-Preserving Evaluation Mode
In [`TabNetPhysicsLoss._forward_probes`](../../src/tabnet/loss.py), the network is temporarily toggled to evaluation mode before computing probe outputs, and restored immediately afterward:

```python
def _forward_probes(self, network, x_unnorm: torch.Tensor) -> torch.Tensor:
    # 1. Normalize input features using stored scaler statistics
    x_norm = (x_unnorm - self.scaler_X_mean) / self.scaler_X_std

    # 2. Temporarily switch to eval mode to use frozen running statistics
    was_training = network.training
    network.eval()
    try:
        # PyTorch TabNet forward returns (out, loss_sparse)
        y_pred_norm, _ = network(x_norm)
    finally:
        # Restore original training state
        if was_training:
            network.train()

    # 3. Unnormalize predictions into physical log10 space
    return y_pred_norm * self.scaler_y_std + self.scaler_y_mean
```

**Why this works:**
- In `eval()` mode, batch normalization uses the stored running mean and variance without updating them and without requiring $B > 1$.
- Autograd graph construction remains fully active because tensors have `requires_grad=True`.
- Exact analytical gradients $\nabla_{\mathbf{W}} \mathcal{L}_{\text{phys}}$ flow smoothly back to all decision steps, feature transformers, and attentive masks.
