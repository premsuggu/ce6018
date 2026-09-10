# Universal & Modular Plotting Suite

This project features a decoupled, dual-mode plotting suite supporting both:
1. **Modular Seismological GMM Visualizations** (imported via `from src.plotting import ...` for GNN notebooks and evaluation scripts).
2. **Universal CLI Plotting Suite** (configured via `src/plotting/config.py` and run via `python src/plotting/run_plots.py` or individual CLI modules).

## Directory Structure (`src/plotting/`)
- `src/plotting/config.py`: **The Control Center.** Centralizes dataset ingestion, checkpoint auto-detection, and prediction generation.
- `src/plotting/kit.py`: Mathematical plotting utilities, ANOVA sigma decomposition, and styling primitives.
- `src/plotting/run_plots.py`: Master sequential runner executing all 6 plotting pipelines.
- **Dual-Mode Modules**:
  - `src/plotting/spectra.py`: Exposes `plot_sensitivity_spectra` and `plot_response_spectra_samples` for GNN, plus CLI `main()` for parametric panels and evaluation scatter.
  - `src/plotting/sigma.py`: Exposes `plot_sigma_decomposition` for GNN, plus CLI `main()` for ANOVA total, inter-event ($\tau$), and intra-event ($\phi$) decomposition.
  - `src/plotting/attenuation.py`: Ground motion attenuation curves (`plot_attenuation_psa`, `plot_attenuation_pga`) with dataset-representative fault mechanism mixture.
  - `src/plotting/residuals.py`: Residual diagnostic distributions and binned feature plots (`plot_residuals_per_feature`, `plot_residuals_distribution`).
  - `src/plotting/regression.py`: Observed vs. predicted 1:1 regression scatter with $\pm 1\sigma$ bounds.
  - `src/plotting/map.py`: Geographic event-station map with magnitude scaling.
  - `src/plotting/performance.py`: Per-period metric curves ($R^2$, RMSE, Bias).
  - `src/plotting/att.py`: Focused attenuation curves with empirical scatter across periods.
  - `src/plotting/resid.py`: Residual plots with equal-count binning and $1\sigma$ error bars.
  - `src/plotting/eda.py`: Dataset parameter distributions and magnitude-distance scatter.
  - `src/plotting/explain.py`: SHAP kernel explainability and global feature attribution.
  - `src/plotting/tables.py`: Summary Excel tables (Data Statistics, Variance Components, Performance Metrics).

## How to Generate Plots
1. Open `src/plotting/config.py` and set your active model and dataset:
    ```python
    ACTIVE_MODEL_PATH = 'results/models/tabnet/source_model_tabnet.zip'
    MODEL_TYPE = 'tabnet'
    DATASET_TYPE = 'nga'
    ```
2. Run the suite:
    - **All plots**: `python src/plotting/run_plots.py`
    - **Specific plot**:
      ```bash
      python src/plotting/spectra.py
      python src/plotting/resid.py
      python src/plotting/att.py
      python src/plotting/sigma.py
      python src/plotting/tables.py
      ```

## Design Principles
- **Total Decoupling & Dual-Mode**: Modules function both as importable libraries for research notebooks and standalone CLI scripts.
- **Robust Schema Adaptation**: Dynamic column alias matching supports flatfiles with different column namings (`'Mw'`, `'mag'`, `'T0.010S'`, `'sa_0.010'`).
- **Mathematical Consistency**: Variance decomposition strictly satisfies $\sigma_{\text{tot}}^2 = \tau^2 + \phi^2$ across all tables and plots.

