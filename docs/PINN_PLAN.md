# Physics-Informed Neural Network (PINN) Plan for Ground Motion Models

Pure data-driven deep learning models like TabNet are prone to "overfitting the gaps" in seismic datasets, leading to unphysical behaviors like spectral curve crossing, jaggedness, or inverse scaling (e.g., predicting higher ground motions at farther distances).

To fix this, we can inject physics-informed regularization into the custom loss function. By penalizing the network when it violates known seismological rules, we act as a "teacher" forcing the model to learn the underlying physics of the Ground Motion Model (GMM).

## 1. Proposed Physical Constraints

### A. Distance Attenuation Monotonicity (Geometric Spreading)
*   **The Physics:** Ground motion intensity (PGA, PGV, SA) must decay monotonically as Epicentral Distance ($R_{epi}$) increases due to geometric spreading and anelastic attenuation.
*   **The Problem:** Neural networks sometimes learn positive bumps at distant ranges if the dataset is sparse or messy.
*   **The Constraint:** $\frac{\partial \text{SA}}{\partial R_{epi}} \le 0$

### B. Magnitude Scaling Monotonicity
*   **The Physics:** A larger earthquake ($M_w$) releases more energy, resulting in equal or greater shaking at a given distance.
*   **The Problem:** The model might predict $M_w = 6.0$ generating stronger shaking than $M_w = 6.5$ at certain periods.
*   **The Constraint:** $\frac{\partial \text{SA}}{\partial M_w} \ge 0$

### C. Site Class Amplification (Rock vs. Soil)
*   **The Physics:** Softer soils (lower $V_{s30}$) typically amplify ground motions compared to hard rock (higher $V_{s30}$).
*   **The Constraint:** $SA(\text{Site C}) \ge SA(\text{Site A})$ under similar conditions (ignoring extreme non-linear soil behavior at very high PGA for now).

### D. Spectral Smoothness
*   **Status:** You already have `spectral_smoothness_penalty_from_scaled` implemented. We will retain this to prevent jagged spectral curves.

---

## 2. Implementation Strategy: The "Perturbation" Method

Calculating exact analytical gradients (e.g., using `torch.autograd.grad`) in TabNet is computationally expensive and complex. Instead, we can use a highly effective **Finite Difference / Perturbation approach** directly within the training loop.

For every training batch, the loss function will create "synthetic twins" of the input data slightly shifted in one physical dimension, and compare the outputs.

**Example: Distance Penalty Logic**
```python
def distance_attenuation_penalty(model, x_batch, y_pred, epid_idx, delta=0.1):
    # 1. Perturb the batch by pushing it further away (increase EpiD)
    x_far = x_batch.clone()
    x_far[:, epid_idx] += delta # e.g., slightly increment log10_EpiD
    
    # 2. Get predictions for this 'farther' batch
    y_far = model(x_far)[0] if isinstance(model(x_far), tuple) else model(x_far)
    
    # 3. Y_far SHOULD be <= Y_pred. If Y_far > Y_pred, we penalize it!
    # ReLU zeros out negative values (which are physically correct) and penalizes positive ones.
    penalty = torch.relu(y_far - y_pred).mean()
    return penalty
```

**Overall Custom Loss Function Pipeline:**
$$ \text{Total Loss} = \text{MSE} + \lambda_{smooth} \mathcal{L}_{smooth} + \lambda_{dist} \mathcal{L}_{dist} + \lambda_{mag} \mathcal{L}_{mag} $$

---

## 3. Discussion Points Before Implementation

1.  **Which constraints are priority?** Are you observing magnitude scaling inversions, or is distance attenuation the main culprit in your parametric plots?
2.  **Trade-off Warning:** Enforcing strong physical priors will slightly increase your overall MSE (since the model gives up fitting noise to remain physically valid). This is expected and desired for generalization.
3.  **Site vs. Distance:** Do you want to apply all of the above (Magnitude, Distance, Site Class), or start with just distance/magnitude monotonically?

*Review this plan and let me know how you'd like to proceed!*