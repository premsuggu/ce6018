# Physics-Informed Transfer Learning for Ground Motion Models (GMM)

This document provides a comprehensive overview of the deep learning pipeline used to transfer a pre-trained global Ground Motion Model (GMM) based on NGA-West2 to a localized dataset for the Himalayan region. 

The pipeline uses **PyTorch TabNet** and heavily integrates **Physics-Informed Neural Network (PINN)** principles to ensure the resulting model remains seismologically realistic, even when fine-tuned on a much smaller, noisier target dataset.

---

## 1. Project Architecture & Codebase Structure

The fine-tuning pipeline is primarily split across two files:

### `him_tabnet.ipynb` (The Orchestrator)
This Jupyter Notebook serves as the high-level orchestrator for the entire transfer learning process. Its primary responsibilities include:
- **Environment Setup:** Loading the NGA-West2 (Source) and Himalayan (Target) datasets.
- **Hyperparameter Optimization:** Utilizing `Optuna` to run multiple training trials, searching for the optimal learning rate, batch size, freezing depth, and—most importantly—the weights for the physics and anchor penalties (`anchor_lambda`, `physics_lambda`).
- **Final Training & Evaluation:** Taking the best hyperparameters, training the final transfer model, and generating high-resolution parametric and attenuation plots for visual inspection.

### `src/tabnet_physics_finetune.py` (The Core Engine)
This Python module is the engine room of the project. It handles all the complex PyTorch logic, loss calculations, and data manipulation. Key components include:
- **`prepare_transfer_bundle`**: Aligns the features of the Himalayan dataset with the original NGA-West2 source model. It automatically identifies common spectral periods (e.g., $SA$ at $0.01s, 0.1s$) and drops unsupported columns (like PGV) from the target scaler.
- **`train_with_physics`**: The custom training loop that executes the forward pass, computes the hybrid loss function (Data + Anchor + Physics), and updates the network weights.
- **`physics_regularized_loss`**: The mathematical core that probes the model for physical realism.
- **Plotting Utilities**: Advanced matplotlib scripts (`plot_parametric_spectra`, `plot_focused_attenuation`) that visualize the model's attenuation behavior and magnitude scaling in log-log space.

---

## 2. The Physics-Informed Fine-Tuning Strategy

When training deep neural networks on small datasets (like the Himalayan ground motion data), the model is prone to overfitting. It might memorize the noise in the data, leading to "wiggly" or physically impossible attenuation curves. 

To combat this, the `train_with_physics` loop uses a **Hybrid Loss Function** composed of three distinct parts:

### A. Data Loss (`data_loss`)
This is the standard Mean Squared Error (MSE) between the model's predicted Spectral Acceleration (SA) and the actual recorded SA from the Himalayan dataset.
- **Domain:** Calculated in the $log_{10}$ domain to handle the exponential nature of ground motion.
- **Goal:** Fit the empirical data as accurately as possible.

### B. Anchor Loss (`anchor_loss`)
Also known as "Knowledge Retention", this penalty prevents **catastrophic forgetting**. 
- **Mechanism:** During training, the inputs are passed through both the *current* fine-tuning model and the frozen *NGA-West2 Source Model*. The MSE between their outputs is calculated.
- **Goal:** Ensure the model doesn't drift too far from the robust, globally learned seismological relationships of the source model. It acts as an elastic tether back to the base model.

### C. Physics Loss (`physics_loss`)
This is a custom regularization penalty that actively enforces known seismological laws on the model's predictions.
- **Mechanism:** Instead of evaluating the loss on the dataset, the `physics_regularized_loss` function actively generates *synthetic* "probe" data points during every batch. It isolates variables by holding everything constant except for Distance ($R_{jb}$) or Magnitude ($M_w$), and measures the slope and curvature of the network's predictions.

It enforces two critical physical laws:

1. **Distance Attenuation Constraints:**
   - **Monotonicity:** Shaking must decrease as distance increases. If the model predicts stronger shaking further away ($\Delta y > 0$), a severe squared penalty is applied.
   - **Curvature (Convexity):** Attenuation curves typically flatten out at massive distances in log-log space. If the model predicts an increasingly steep drop-off (concavity, $\Delta^2 y < 0$), it is penalized.

2. **Magnitude Scaling Constraints:**
   - **Monotonicity:** Larger magnitude earthquakes must produce stronger shaking. If the model predicts weaker shaking for a larger earthquake ($\Delta y < 0$), it is penalized.
   - **Curvature (Concavity):** Magnitude scaling naturally saturates (flattens out) at extreme magnitudes due to finite fault limits. If the model predicts an exponential explosion of shaking (convexity, $\Delta^2 y > 0$), it is heavily penalized.

By summing these penalties, the total loss function naturally guides the TabNet model to find a solution that accurately fits the Himalayan data *while* strictly obeying the laws of physics.

---

## 3. Execution Flow

When executing the transfer learning pipeline, the following sequence occurs:

1. **Data Ingestion:** `prepare_transfer_bundle` extracts the common spectral periods and builds the $X$ and $y$ data scalers using the Source data to maintain domain consistency.
2. **Optimization Search:** Optuna runs ~20 trials. In each trial, it selectively unfreezes a portion of the network (transfer depth) and tests different combinations of `physics_lambda` (how strictly to enforce physics) and `anchor_lambda` (how strictly to tether to the source model).
3. **Training & Regularization:** During backpropagation, the model receives gradients from empirical data errors, source model drift, and physics violations simultaneously.
4. **Validation:** The model's validation loss determines the best trial. Early stopping is used to prevent overfitting.
5. **Artifact Generation:** The winning model is loaded, evaluated on the test set, and passed to the plotting functions. The plotting functions explicitly convert the $log_{10}$ predictions back to the linear domain to plot beautifully smoothed, non-crossing attenuation curves against the raw dataset scatter points.
