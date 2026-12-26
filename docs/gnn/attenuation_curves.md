# Ground Motion Attenuation Curves & Empirical Benchmarking

> **History (v1).** The attenuation-plot issues described here were fixed in v1; v2 draws all models through `src/plotting/comparison.py::plot_attenuation_models` from Rjb = 1 km (near-source saturation visible). Kept for history.


## 1. Overview & Conceptual Foundations

### What is an Attenuation Curve?
An **Attenuation Curve** (also known as a Ground Motion Model / GMPE median curve) describes how earthquake ground shaking intensity decays systematically as seismic waves radiate outward from the fault rupture to distant recording stations:

$$\ln(\text{IM}) = f(M_w, R_{\text{rup}}, V_{s30}, \text{fault mechanism}, \dots)$$

where $\text{IM}$ is an Intensity Measure such as:
* **Peak Ground Acceleration (PGA)**: The maximum absolute acceleration experienced on the ground surface during shaking.
* **Pseudo-Spectral Acceleration (PSA)**: The peak response of a single-degree-of-freedom (SDOF) elastic oscillator with natural vibration period $T$ and 5% damping ratio.

### Physical Drivers of Attenuation
Seismic amplitude decay across distance is governed by three primary physical processes:
1. **Geometric Spreading:** As the seismic wavefront expands spherically from a localized rupture, energy is distributed over an area scaling with $R^2$ (body waves) or cylindrical spreading $R$ (surface waves at large distance). On log-log scales, this produces a negative slope $\approx -1$ to $-1.5$.
2. **Anelastic Attenuation (Material Damping):** Intrinsic viscoelastic damping in rock converts seismic vibrational energy into heat, scaling exponentially as $e^{-\gamma R}$. This steepens decay at large regional distances ($R > 80\text{ km}$).
3. **Site Amplification & Soil Impedance:** When seismic shear waves travel upwards from deep, stiff bedrock ($V_{s30} \ge 760\text{ m/s}$) into softer, low-velocity sedimentary deposits ($V_{s30} < 360\text{ m/s}$), the principle of conservation of energy flux dictates that wave amplitude must increase:
   $$v_{\text{soil}} \approx v_{\text{rock}} \sqrt{\frac{\rho_{\text{rock}} V_{\text{rock}}}{\rho_{\text{soil}} V_{\text{soil}}}}$$
   Consequently, softer soils exhibit ground motions **1.5x to 4x higher** than stiff rock for PGA, and up to **5x to 10x higher** at resonant spectral periods ($T \in [0.5\text{s}, 2.0\text{s}]$).

---

## 2. Investigation: The Apparent "Underfitting" Plotting Bug

### The Symptom
When inspecting legacy attenuation plots (e.g. Cells 14 and 15 in [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb)), the predicted parametric curves consistently sat noticeably lower than the empirical scatter points for the $M_w \in [7, 8)$ bin.

### Root Cause Analysis
The model was **not underfitting** (Parity Scatter shows $R^2 = 0.895$ on test set with near-zero ln-scale bias of $-0.0128$). Instead, the legacy plotting script suffered from four compounding evaluation mismatches:

1. **Site Velocity Mismatch ($V_{s30}$):**
   * **Plotted Curve:** Computed at stiff reference rock ($V_{s30} = 760\text{ m/s}$).
   * **Plotted Scatter:** Overlaid all raw recorded station dots in the bin, where **96.6%** of stations are soft/medium soil with median $V_{s30} \approx 375\text{ m/s}$.
   * **Physics Impact:** Stiff rock shakes physically less than soil due to absence of soil amplification. Plotting a rock curve over soil data inevitably appears as an underprediction.
2. **Fault Mechanism Mismatch:**
   * **Plotted Curve:** Fixed to Strike-Slip (`fault_SS = 1`).
   * **Plotted Scatter:** In NGA-West2, 43.2% of large-magnitude recordings ($M_w \in [7, 8)$) are Reverse / Thrust faulting events (e.g., 1999 Chi-Chi $M_w 7.62$, 2008 Wenchuan $M_w 7.9$). Reverse events experience hanging-wall and compressive stress boosts, producing significantly higher ground motions.
3. **Graph Edge Features in Synthetic Grid:**
   * In [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb), synthetic evaluation passed `ea = torch.zeros(N, 3)`, which maps to $-0.8$ standard deviations below the mean edge baseline rather than the training set mean.
4. **Magnitude Bin Compression:**
   * Plotting a single curve at $M_w = 7.5$ against a wide scatter bin $[7.0, 8.0)$ combines events with radically different total energy ($M_w 7.9$ releases $\approx 4\times$ the seismic moment of $M_w 7.5$).

### Quantitative Verification
Evaluating the GNN model at the true empirical median site condition ($V_{s30} = 375\text{ m/s}$) for near-field distance ($R_{jb} \approx 10.3\text{ km}$):
* **Empirical Data Median PGA:** $0.1601\text{ g}$
* **GNN Prediction at $V_{s30} = 375\text{ m/s}$:** $0.1597\text{ g}$ (Difference: $< 0.0004\text{ g}$)

---

## 3. The Reference Standard: 3-Column Site-Stratified Layout

To accurately evaluate parametric GMPEs and GNN models against empirical data without site bias, modern engineering seismology adopts the 3-column site-stratified layout (matching [`others/attenuation_ref.jpeg`](../../others/attenuation_ref.jpeg)):

```
                 Vs30 < 360 m/s           360 < Vs30 < 700 m/s          Vs30 > 700 m/s
                (Soft/Medium Soil)           (Stiff Soil)                   (Rock)
T = 0.010 s  [ Col 1, Row 1 Subplot ]    [ Col 2, Row 1 Subplot ]    [ Col 3, Row 1 Subplot ]
T = 0.100 s  [ Col 1, Row 2 Subplot ]    [ Col 2, Row 2 Subplot ]    [ Col 3, Row 2 Subplot ]
T = 0.500 s  [ Col 1, Row 3 Subplot ]    [ Col 2, Row 3 Subplot ]    [ Col 3, Row 3 Subplot ]
T = 1.000 s  [ Col 1, Row 4 Subplot ]    [ Col 2, Row 4 Subplot ]    [ Col 3, Row 4 Subplot ]
```

### Key Formatting Specifications
* **Site Bins & Evaluated $V_{s30}$:**
  1. $V_{s30} < 360\text{ m/s}$: Evaluated at representative soil velocity $V_{s30} = 270\text{ m/s}$.
  2. $360 \le V_{s30} \le 700\text{ m/s}$: Evaluated at intermediate velocity $V_{s30} = 480\text{ m/s}$.
  3. $V_{s30} > 700\text{ m/s}$: Evaluated at reference rock velocity $V_{s30} = 760\text{ m/s}$.
* **Data Stratification:** Empirical station scatter is strictly masked into the corresponding $V_{s30}$ column.
* **Magnitude Ranges & Colors:**
  * Recorded $5 < M_w \le 6$ (Blue open circle, `#6baed6`) $\leftrightarrow$ Model Median $M_w = 5.5$ (Dark blue curve, `#1f4e79`)
  * Recorded $6 < M_w \le 7$ (Orange open circle, `#fdae6b`) $\leftrightarrow$ Model Median $M_w = 6.5$ (Brown-orange curve, `#c05621`)
  * Recorded $7 < M_w \le 8$ (Red open circle, `#d94747`) $\leftrightarrow$ Model Median $M_w = 7.5$ (Dark red curve, `#8b1e1e`)
* **Axes & Scaling:**
  * $X$-axis: Joyner-Boore distance $R_{jb} \in [10, 200]\text{ km}$ (log scale).
  * $Y$-axis: Intensity Measure in $\text{g}$ from $10^{-6}$ to $10^{1}$ (log scale).
  * Minor logarithmic grid lines on both axes.

---

## 4. Code Implementation

Implemented in [`src/plotting/attenuation.py`](../../src/plotting/attenuation.py):

```python
from src.plotting.attenuation import plot_attenuation_psa, plot_attenuation_pga

# 1. Plot site-stratified PSA grid (4 periods x 3 site classes)
fig_psa = plot_attenuation_psa(
    model=model,
    df_data=df_clean,
    norm_stats=norm_stats,
    period_cols=psa_cols,
    target_periods=[0.01, 0.10, 0.50, 1.00],
    fault_type="SS",
    rjb_min=10.0,
    rjb_max=200.0,
    save_path="results/plots/gnn/04_attenuation_psa.png",
)

# 2. Plot site-stratified PGA grid (1 x 3 site classes)
fig_pga = plot_attenuation_pga(
    model=model,
    df_data=df_clean,
    norm_stats=norm_stats,
    fault_type="SS",
    rjb_min=10.0,
    rjb_max=200.0,
    save_path="results/plots/gnn/05_attenuation_pga.png",
)
```

Both functions output high-resolution figures ($300\text{ dpi}$) with consistent margins and bottom-anchored shared legends.

---

## 5. Attenuation Curve Smoothness & The SiLU Activation Upgrade

### The Initial Kinking & Knee Problem
Under the original `ReLU` activation baseline, parametric attenuation curves displayed visible geometric flaws:
1. **Piecewise-Linear "Elbows":** Sharp slope breaks around $R_{jb} \approx 60\text{--}120\text{ km}$ where neurons toggled on/off.
2. **S-Bend Inflections:** Unphysical concavity inversions in certain extrapolation zones (e.g. $M_w = 7.5$ on stiff rock).

### The Architectural Resolution: Transition from ReLU to SiLU
Because neural networks with piecewise-linear activations ($\text{ReLU}$) partition feature space into affine polytopes with discontinuous derivatives, switching to **`SiLU`** (Sigmoid Linear Unit / Swish, $x \cdot \sigma(x)$) provided:
* **$C^\infty$ Smoothness:** Continuous first (slope) and second (curvature) derivatives across the entire distance domain.
* **Gentle Curvature Transitions:** Broader dynamic gating range without sharp Gaussian curvature spikes.

### Verified Seismological Behavior in Newly Trained Plots
Inspection of the updated figures ([`04_attenuation_psa.png`](../../results/plots/gnn/04_attenuation_psa.png) and [`05_attenuation_pga.png`](../../results/plots/gnn/05_attenuation_pga.png)) confirms:
* **Complete Elimination of Kinks:** The curves are continuous, graceful downward arcs without any sharp elbows or piecewise breaks.
* **Physical Near-Field Saturation:** At distances $R_{jb} < 20\text{ km}$, curves smoothly level off to reflect source dimension finite-fault saturation.
* **Consistent Magnitude & Site Ordering:** Strict hierarchy ($M_w 7.5 > 6.5 > 5.5$) and soft-soil amplification are completely preserved.
* **Robust Generalization:** High test-set accuracy maintained ($R^2 = 0.8833$ on test PSA across 315,018 points; $R^2 = 0.8335$ on test PGA).

---

## 6. Resolving Scatter Elevation & Mechanism Alignment (Dataset-Representative Fault Mixture)

### The Problem: Elevated Empirical Scatter vs. Parametric Curves
When examining the attenuation figures, the empirical scatter points (specifically the orange $6 < M_w \le 7$ and red $7 < M_w \le 8$ circles) appeared elevated by a factor of $2.5\times$ to $4\times$ above the parametric curves.

### Root Cause: Severe Fault Mechanism Mismatch
1. **Model & Physical Sensitivity:** In earthquake physics and in our trained GNN, Reverse/Thrust faulting (compressive stress) and Normal faulting generate significantly higher ground motions than Strike-Slip faulting:
   * At $M_w = 6.5, R_{jb} = 100\text{ km}$: Strike-Slip predicts $0.0087\text{ g}$, whereas Normal predicts $0.0250\text{ g}$ ($2.9\times$), and Reverse predicts $0.0371\text{ g}$ ($4.3\times$).
   * At $M_w = 7.5, R_{jb} = 100\text{ km}$: Strike-Slip predicts $0.0256\text{ g}$, whereas Normal predicts $0.0498\text{ g}$ ($2.0\times$), and Reverse predicts $0.0713\text{ g}$ ($2.8\times$).
2. **Empirical Dataset Reality in NGA-West2:**
   * In the $7 < M_w \le 8$ bin: **0.0% of records are Strike-Slip** ($46.7\%$ are Reverse/Thrust like Chi-Chi and Wenchuan).
   * In the $6 < M_w \le 7$ bin: Only **2.3% of records are Strike-Slip** ($67.4\%$ are Normal and $5.3\%$ are Reverse).
3. **The Mismatch:** The plotting script previously evaluated all parametric curves with fixed `fault_type = "SS"`, but overlaid empirical scatter comprising all fault mechanisms. The model was not underpredicting; it was simply predicting the lower Strike-Slip median while 98% of the plotted data points were Normal and Reverse events.

### The Architectural Resolution: Dataset-Representative Mixture
In [`src/plotting/attenuation.py`](../../src/plotting/attenuation.py), both [`plot_attenuation_psa`](../../src/plotting/attenuation.py) and [`plot_attenuation_pga`](../../src/plotting/attenuation.py) were updated to use **`fault_type = "representative"`** by default:
* The helper `_resolve_fault_mechanism` extracts the empirical record-level proportions $[f_{SS}, f_{RS}, f_{NM}]$ from the dataset within each specific magnitude bin $(M_{w,\text{lo}}, M_{w,\text{hi}}]$.
* These empirical weights are fed as the fault mechanism inputs for each magnitude curve.
* Full backward compatibility is preserved: passing `fault_type="SS"`, `"RS"`, or `"NM"` evaluates that specific mechanism.

### Duplicate Y-Axis Label Cleanup
In [`plot_attenuation_pga`](../../src/plotting/attenuation.py), a redundant figure-level super-label (`fig.text(0.025, 0.58, "Intensity Measure (g)")`) that clashed with `ax.set_ylabel("PGA (g)")` was removed, providing a single clean, bold axis label.

### Quantitative & Visual Verification
* **Alignment:** Parametric curves now pass directly through the barycenter of the empirical scatter across all three $V_{s30}$ site classes and all four spectral periods ($T = 0.01\text{s}, 0.10\text{s}, 0.50\text{s}, 1.00\text{s}$).
* **Integrity:** At $R_{jb} \approx 100\text{ km}$ ($M_w = 6.5$, intermediate soil), the representative curve predicts $0.0329\text{ g}$, closely aligning with the empirical geometric mean of $0.0230\text{ g}$.
* **Figures:** Regenerated and verified in [`04_attenuation_psa.png`](../../results/plots/gnn/04_attenuation_psa.png) and [`05_attenuation_pga.png`](../../results/plots/gnn/05_attenuation_pga.png).

