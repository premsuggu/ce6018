# Universal Plotting Suite

This project features a decoupled, configuration-driven plotting engine designed to support all current and future models (ANN, TabNet, LSTM, GAN, etc.).

## Directory Structure
- `plotting/config.py`: **The Control Center.** Define your active model path, model type, and dataset here.
- `plotting/kit.py`: A library of "dumb" plotting functions that only take raw numeric arrays.
- `plotting/run_plots.py`: Master runner that executes all plots at once.
- Individual scripts:
    - `plotting/eda.py`: Dataset distribution and M-R scatter plots.
    - `plotting/spectra.py`: R2 scores, prediction scatters, spectral bands, and parametric study panels.
    - `plotting/resid.py`: Residual diagnostic plots with **equal-count binning and 1-sigma bars**.
    - `plotting/att.py`: Focused attenuation curves with data scatter.
    - `plotting/explain.py`: Global feature importance and SHAP analysis.
    - `plotting/sigma.py`: Total sigma decomposition curves.

## How to Generate Plots
1. Open `plotting/config.py` and set your variables:
    ```python
    ACTIVE_MODEL_PATH = 'results/models/ann/ann_model.pt'
    MODEL_TYPE = 'ann'
    DATASET_TYPE = 'nga'
    ```
2. Run the suite:
    - **All plots**: `python plotting/run_plots.py`
    - **Specific plot**: `python plotting/spectra.py`

## Design Principles
- **Total Decoupling**: Plotting functions in `kit.py` have zero knowledge of model architectures or data loaders.
- **Single Source of Truth**: All model/dataset configuration is centralized in `config.py`.
- **Automatic Overwrite**: Plots are saved to the `plots/` directory with static names, ensuring you only ever keep the results of your most recent evaluation run.
