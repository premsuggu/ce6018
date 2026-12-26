# TabNet Model Architecture for Seismic Ground Motion Prediction

> **v2 (Dec 2026).** Hyper-parameters are now tuned with Optuna under the shared protocol
> (`results/tuning/tabnet_nga_best.json`): **n_d = n_a = 32, n_steps = 4, γ = 1.02, n_independent = 3,
> n_shared = 2, momentum = 0.38, λ_sparse = 3.5e-5, lr = 0.0127, batch 128, virtual batch 128,
> weight decay 1.8e-5**. The table below describes the v1 defaults and the role of each parameter.


This document provides a detailed breakdown of the **TabNet** architecture implemented in [`src/tabnet/model.py`](../../src/tabnet/model.py) for predicting multi-period pseudo-spectral accelerations ($\text{PSA}$) and peak ground acceleration ($\text{PGA}$).

---

## 1. Architectural Concept & Motivation

In classical seismology, Ground Motion Prediction Equations (GMPEs / GMMs) are parametric non-linear regression models (e.g., Abrahamson et al., 2014; Boore et al., 2014). While standard Multi-Layer Perceptrons (MLPs) can approximate arbitrary functions, they are prone to overfitting tabular features, fail to represent non-linear feature interactions cleanly, and act as opaque black boxes.

TabNet (Arik & Pfister, 2021) overcomes these challenges through:
1. **Sequential Attention Mechanism:** At each decision step, an *Attentive Transformer* selects which input features to attend to using sparse masks.
2. **Feature Reuse & Sharing:** A *Feature Transformer* processes the selected features through both shared layers (across all steps) and step-dependent layers using Gated Linear Units (GLUs).
3. **Additive Decision Assembly:** Predictions are aggregated linearly across all decision steps, mimicking gradient-boosted decision trees while maintaining end-to-end differentiability.

```mermaid
flowchart TD
    In["Normalized Input (8D)"] --> FT0["Initial Feature Transformer"]
    FT0 --> Step1["Decision Step 1"]
    
    subgraph Step1 ["Decision Step 1"]
        AT1["Attentive Transformer (Sparsemax Mask)"] --> Split1["Select Features M1"]
        Split1 --> FT1["Feature Transformer (Shared + Step GLU)"]
        FT1 --> Out1["Step Output d1 (n_d=32)"]
        FT1 --> Feedback1["Attention State a1 (n_a=32)"]
    end
    
    Feedback1 --> Step2["Decision Step 2"]
    
    subgraph Step2 ["Decision Step 2"]
        AT2["Attentive Transformer (Sparsemax Mask)"] --> Split2["Select Features M2"]
        Split2 --> FT2["Feature Transformer (Shared + Step GLU)"]
        FT2 --> Out2["Step Output d2 (n_d=32)"]
        FT2 --> Feedback2["Attention State a2 (n_a=32)"]
    end
    
    Feedback2 --> Step3["Decision Step 3"]
    
    subgraph Step3 ["Decision Step 3"]
        AT3["Attentive Transformer (Sparsemax Mask)"] --> Split3["Select Features M3"]
        Split3 --> FT3["Feature Transformer (Shared + Step GLU)"]
        FT3 --> Out3["Step Output d3 (n_d=32)"]
    end
    
    Out1 --> Sum["Aggregated Representation d = ReLU(sum(di))"]
    Out2 --> Sum
    Out3 --> Sum
    Sum --> LinearHead["Final Linear Projection (32 -> 91)"]
    LinearHead --> Pred["Predictions (91D: 1 PGA + 90 PSA)"]
```

---

## 2. Mathematical Components of TabNet

### 2.1 Attentive Transformer & Sparse Selection
At decision step $i$, the attentive transformer computes a mask $\mathbf{M}[i] \in \mathbb{R}^{B \times D}$ that dictates which features enter the feature transformer:

$$\mathbf{M}[i] = \text{sparsemax}\left( \mathbf{P}[i-1] \cdot h_i(\mathbf{a}[i-1]) \right)$$

where:
- $\mathbf{a}[i-1] \in \mathbb{R}^{B \times n_a}$ is the representation from the previous decision step.
- $h_i(\cdot)$ is a linear layer followed by Ghost Batch Normalization.
- $\mathbf{P}[i-1] = \prod_{j=1}^{i-1} (\gamma - \mathbf{M}[j])$ is the **prior scale**, encouraging the model to attend to features that have not yet been heavily used in prior steps. Here $\gamma = 1.3$ controls the reuse penalty.
- $\text{sparsemax}$ is the Euclidean projection onto the probability simplex, forcing many feature weights to be exactly zero.

### 2.2 Feature Transformer
Once the masked features $\mathbf{x}_{\text{selected}} = \mathbf{M}[i] \odot \mathbf{x}$ are extracted, they are passed through a Feature Transformer comprising:
1. **Shared GLU Blocks (2 layers):** Parameters are shared across all decision steps, capturing general tabular interactions.
2. **Decision-Step Dependent GLU Blocks (2 layers):** Parameters are specific to step $i$, capturing stage-specific non-linear relationships.

Each block employs a **Gated Linear Unit (GLU)** with residual connections:
$$\text{GLU}(\mathbf{z}) = \text{Linear}_1(\mathbf{z}) \otimes \sigma(\text{Linear}_2(\mathbf{z})) \cdot \sqrt{0.5}$$
where $\sigma$ is the sigmoid function, allowing the network to dynamically gate the flow of information.

The output of the feature transformer at step $i$ is split into:
- Decision vector $\mathbf{d}[i] \in \mathbb{R}^{B \times n_d}$ (used for final output projection).
- Attention state $\mathbf{a}[i] \in \mathbb{R}^{B \times n_a}$ (passed to step $i+1$'s Attentive Transformer).

### 2.3 Multi-Target Linear Head
The total decision representation across $N_{\text{steps}}$ steps is:
$$\mathbf{d}_{\text{total}} = \sum_{i=1}^{N_{\text{steps}}} \text{ReLU}(\mathbf{d}[i])$$

The ground motion predictions are computed through a linear projection:
$$\hat{\mathbf{y}}_{\text{norm}} = \mathbf{W}_{\text{out}} \mathbf{d}_{\text{total}} + \mathbf{b}_{\text{out}}$$
where $\mathbf{W}_{\text{out}} \in \mathbb{R}^{91 \times n_d}$ and $\mathbf{b}_{\text{out}} \in \mathbb{R}^{91}$.

---

## 3. Configuration & Hyperparameter Specifications

The baseline model in [`src/tabnet/model.py`](../../src/tabnet/model.py) uses the following optimized hyperparameters:

| Parameter | Value | Seismological / Architectural Rationale |
| :--- | :--- | :--- |
| `n_d` | 32 | Dimension of the decision prediction layer. Provides sufficient capacity for 91 multi-period targets without overfitting small catalogs. |
| `n_a` | 32 | Dimension of the attention layer feeding forward to the next step. Balanced with `n_d`. |
| `n_steps` | 3 | Number of sequential decision steps. 3 steps naturally capture: (1) Primary geometric distance decay, (2) Magnitude scaling and near-field saturation, and (3) Soil site response and fault mechanism shifts. |
| `gamma` | 1.3 | Feature reuse relaxation parameter. Values > 1 allow features like $R_{jb}$ and $M_w$ to be reused across steps while still encouraging diversity. |
| `lambda_sparse` | $10^{-3}$ | Sparsity loss coefficient to penalize overly diffuse feature attention masks. |
| `momentum` | 0.02 | Ghost Batch Normalization momentum parameter for stable running statistics on small batches. |
| `optimizer` | AdamW | Weight decay ($10^{-4}$) to prevent weight explosion in the GLU projection layers. |
| `learning_rate`| $3 \times 10^{-3}$ | Initial learning rate decayed by `ReduceLROnPlateau` (factor=0.5, patience=5). |

---

## 4. Input Normalization & Scaling Strategy

TabNet operates on normalized features and targets via `StandardScaler`:
$$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x} - \boldsymbol{\mu}_X}{\boldsymbol{\sigma}_X}, \quad \mathbf{y}_{\text{norm}} = \frac{\mathbf{y} - \boldsymbol{\mu}_Y}{\boldsymbol{\sigma}_Y}$$

### Scaler Serialization
The feature and target statistics ($\boldsymbol{\mu}_X, \boldsymbol{\sigma}_X, \boldsymbol{\mu}_Y, \boldsymbol{\sigma}_Y$) are saved alongside the model weights into [`results/models/tabnet/seismic_tabnet_nga.zip`](../../results/models/tabnet/seismic_tabnet_nga.zip) and [`seismic_tabnet_nga_metadata.json`](../../results/models/tabnet/seismic_tabnet_nga_metadata.json).

When calling [`load_tabnet_bundle`](../../src/tabnet/model.py), these normalization statistics are automatically reloaded and attached to the predictor, guaranteeing zero scaler mismatch during inference and transfer learning.
