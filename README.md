# Earthquake Ground Motion Prediction Project

This repository provides a modular, production-ready framework for seismic ground motion prediction and analysis. It implements various deep learning architectures—including multi-output Artificial Neural Networks (ANN) and TabNet—to predict full response spectra from the NGA-West2 and Himalayan datasets.

---

## Project Structure

### 1. Models (`src/`)
The source code is organized for maximum modularity and reusability:
- **`src/data_loader.py`**: Centralized engine for loading and cleaning NGA and Himalayan datasets. It handles all Excel/CSV reading, log-transformations, and train/test splitting.
- **`src/utils.py`**: Shared utilities for all models, including log-domain loss functions, spectral smoothness penalties, and physical unit evaluation (R2, MAE, RMSE, MAPE).
- **`src/ann.py`**: Standalone implementation of a multi-output Artificial Neural Network.
- **`src/tabnet/`**: Isolated directory for TabNet implementations, including cross-regional transfer learning logic (NGA to Himalaya).

### 2. Universal Plotting Suite (`plotting/`)
A decoupled, configuration-driven plotting engine capable of evaluating any model in the repository:
- **Configure**: Change `ACTIVE_MODEL_PATH`, `MODEL_TYPE`, and `DATASET_TYPE` in `plotting/config.py`.
- **Run**: Execute `python plotting/run_plots.py` to generate a full suite of diagrams:
    - **EDA**: Dataset distributions and M-R scatters.
    - **Performance**: R2 bars, spectral bands, and observed vs. predicted scatters.
    - **Diagnostics**: Residual plots with equal-count binning and 1-sigma bars.
    - **Physical consistency**: Parametric spectra panels and focused attenuation curves.
    - **Interpretability**: Global feature importance and SHAP analysis.

### 3. Checkpoints & Results
- **Models**: Saved in `results/models/` (e.g., `ann/`, `tabnet/`).
- **Plots**: All visualizations are generated in the `plots/` directory.

---

## Detailed Documentation
For deep dives into specific components, refer to the following guides:
- [Multi-Output ANN Guide](docs/ANN.md)
- [TabNet & Transfer Learning Guide](docs/TABNET.md)
- [Universal Plotting Suite Guide](docs/PLOTTING.md)

---

## Workflow Features
All training scripts (`ann.py`, `tabnet_src.py`, etc.) support a standardized lifecycle controlled via flags:
- **Evaluation (Default)**: Automatically loads the existing checkpoint and runs test metrics.
- **Continuation**: Set `CONTINUE_TRAINING = True` to resume training from a saved state.
- **Retrain**: Set `FORCE_RETRAIN = True` to start fresh from scratch.

---

## Environment
- **Framework**: PyTorch with CUDA support.
- **Key Libraries**: `pytorch-tabnet`, `scikit-learn`, `shap`, `pandas`, `matplotlib`.
- **Fast Data Loading**: Powered by `python-calamine`.

# Team
- Prem
- Aneesh