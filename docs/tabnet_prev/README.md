# TabNet Ground Motion Modeling: Complete Documentation

This documentation provides a comprehensive overview of the TabNet-based ground motion prediction pipeline developed so far. It covers data preparation, the physics-informed loss function, source model training, transfer learning, and evaluation. This serves as a historical record to replicate this work, especially before codebase cleanups.

## 1. Overview of the Pipeline

The project utilizes **PyTorch TabNet** (an attentive tabular neural network) to predict ground motion metrics—specifically Peak Ground Acceleration (PGA) and Spectral Accelerations (SA) at various periods. 

The pipeline is split into two major phases:
1. **Source Model Training (NGA-West2)**: A TabNet model is trained on a large, generic earthquake dataset (NGA-West2). To ensure the model learns physically plausible relationships, a custom **Physics-Informed Loss** is applied during training.
2. **Transfer Learning (Himalayan Data)**: The pre-trained source model is fine-tuned on a smaller, region-specific dataset (Himalayan earthquakes).

## 2. Codebase Structure

The TabNet workflow spans the following key files:
- **`src/tabnet_physics_finetune.py`**: The core library containing data preparation functions, the physics-regularized loss function, the PyTorch training loop, and evaluation/plotting logic.
- **`tabnet_src.ipynb`**: Notebook for training the physics-informed source model on the NGA-West2 dataset.
- **`him_tabnet.ipynb`**: Notebook for fine-tuning the pre-trained model on the Himalayan dataset using physics constraints.
- **`tabnet_himalaya2.ipynb`**: An older iteration of the transfer learning pipeline that used standard MSE loss (no physics constraints) and manual network truncation.
- **`tabnet_search.ipynb` & `tabnet.ipynb`**: Older files used for initial TabNet architecture exploration and hyperparameter tuning.

---

## 3. Core Logic (`src/tabnet_physics_finetune.py`)

### 3.1 Data Preparation
The dataset uses specific input features to predict PGA and Spectral Acceleration at various periods. 

**Features:**
* `Earthquake Magnitude` ($M_w$)
* `Joyner-Boore Dist.` ($R_{JB}$)
* `Mechanism Based on Rake Angle` (encoded numerical values)
* `NEHRP_Class_Encoded` (Site class category encoded to float)
* `log10_Vs30_proxy` (Proxy for shear-wave velocity)
* `log10_Rjb` (Log of distance)

**Target Outputs:**
* `log10_PGA`
* `log10_T<period>S` (e.g., `log10_T0.010S` to `log10_T4.000S`)

**Key Functions:**
* `prepare_source_bundle()`: Loads NGA-West2, scales inputs (`StandardScaler`), and defines the 92 output columns.
* `prepare_truncated_source_bundle()`: Identical to `prepare_source_bundle`, but truncates the targets to precisely the 27 common periods shared with the Himalayan dataset, ensuring the `StandardScaler` perfectly aligns for transfer learning.
* `prepare_transfer_bundle()`: Loads the Himalayan dataset, applies the `StandardScaler` derived from the source bundle, and prepares 15% validation and test splits.

### 3.2 Physics-Informed Regularization (`physics_regularized_loss`)
Because deep learning models can overfit and produce physically impossible ground motion predictions (e.g., higher acceleration at farther distances), we introduced a **synthetic probing mechanism** inside the loss function.

During each training step, the loss function generates a grid of synthetic earthquake scenarios and predicts their outcomes. It then penalizes the model if it violates known physical laws:

1. **Distance Decay (Attenuation):** Ground motion must decrease as distance ($R_{JB}$) increases.
   * Enforced via a `diffs` penalty across a synthetic distance grid.
2. **Magnitude Scaling:** Ground motion must increase as magnitude ($M_w$) increases.
   * Enforced via a `diffs` penalty across a synthetic magnitude grid.
3. **Curvature Penalty:** Ground motion curves should be relatively smooth, lacking arbitrary "wiggles" or inflection points.
4. **Near-Field Pairwise Constraint:** At very short distances ($R_{JB} < 15$ km), high magnitude earthquakes ($M_w=7.5$) must explicitly produce higher ground motions than lower magnitudes ($M_w=6.5$, $M_w=5.5$). This prevents the model from predicting saturated/inverted near-field curves.

### 3.3 Training Loop (`train_with_physics`)
A custom PyTorch training loop handles the optimization:
* Inputs are dynamically scaled before passing into `TabNetRegressor`.
* Loss = `data_loss` (Log-Domain MSE) + `physics_lambda * physics_loss`.
* *(Note: An `anchor_lambda` was previously experimented with to anchor transfer model predictions to the source model, but was removed as it forced the transfer model to predict out-of-distribution NGA values for Himalayan inputs, destroying the $R^2$).*
* The loop uses Early Stopping based on a combined validation `selection_loss`.

---

## 4. The Source Pipeline (`tabnet_src.ipynb`)

**Goal:** Train a physically robust baseline model on NGA-West2 data.
1. Uses `prepare_truncated_source_bundle` to extract the exact 27 common targets.
2. **Optuna Search:** Optimizes physics hyperparameters (`probe_samples`, `dist_weight`, `mag_weight`) while keeping the base architecture (`n_d`, `n_a`, `n_steps`, etc.) fixed.
3. **Training:** Trains the final model using the best Optuna parameters.
4. **Output:** Saves the model as `tabnetv2/source_physics_finetune/source_physics_finetuned.zip`.

---

## 5. The Transfer Pipeline (`him_tabnet.ipynb`)

**Goal:** Transfer knowledge from the NGA-West2 model to the Himalayan domain while maintaining physical plausibility.
1. Uses `prepare_transfer_bundle` to prepare the Himalayan dataset (scaled using the exact same standard scalers from the source bundle).
2. **Pre-trained Weights:** Loads `source_physics_finetuned.zip`.
3. **Optuna Search:** Searches for the optimal `physics_lambda` (the weight of the physics constraints relative to standard MSE data loss), learning rate, and weight decay.
4. **Training:** Fine-tunes the network using `train_with_physics`. Because the Himalayan dataset is small, the physics constraints act as crucial regularizers to prevent overfitting.
5. **Output:** Generates `transfer_physics_finetuned.zip` and plots parametric spectra and attenuation curves to visually verify physical plausibility.

---

## 6. Old Transfer Pipeline (`tabnet_himalaya2.ipynb`)

*(Included for historical completeness)*
* This notebook trained the transfer model **without** the physics loss (`train_with_physics`).
* Because the source model was originally trained on 92 output periods, this notebook used manual network surgery (`model.network.output_dim = 27`, rebuilding the final fully-connected mapping matrix) to truncate the model to the Himalayan data's 27 periods.
* It achieved high $R^2$ values by relying purely on MSE loss, but the resulting attenuation curves were highly jagged, unphysical, and overfitted to the small Himalayan dataset, which motivated the creation of the `physics_regularized_loss` pipeline.

---

## 7. Known Pitfalls & Solutions
* **Scaler Mismatches:** If the Source and Transfer datasets drop NaN values differently (e.g. dropping rows missing PGV vs. ignoring PGV), the `StandardScaler` means/variances will diverge. This results in mathematically mangled inverse transforms and highly negative $R^2$ values during transfer evaluation. (Fixed by forcing both to use `prepare_source_bundle` logic under the hood).
* **Anchor Loss in Transfer Learning:** Penalizing the transfer model for deviating from the base model's predictions (`anchor_loss`) works well for identically distributed data. But for domain transfer (NGA $\rightarrow$ Himalaya), the base model is fundamentally out-of-distribution (yielding $R^2 \approx -0.84$). Anchoring forces the transfer model to replicate this bad behavior, crippling its performance. (Fixed by hardcoding `anchor_lambda = 0.0`).
