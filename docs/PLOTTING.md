# Plotting Suite Documentation

This project contains a centralized suite of plotting scripts located in the `plotting/` directory. These scripts are designed to generate publication-quality diagrams for the TabNet models and dataset analysis.

## Directory Structure
- `plotting/core.py`: Core utilities, data loading, and shared configuration.
- `plotting/kit.py`: Plotting components and logic (synchronized with the `tabnet_himalaya2.ipynb` notebook).
- `plotting/eda.py`: Generates dataset distribution and M-R scatter plots.
- `plotting/eval.py`: Generates R² performance bars, observed vs. predicted scatters, and spectral comparisons.
- `plotting/spectra.py`: Generates parametric spectral studies (varying Magnitude, Distance, Site, and Mechanism).
- `plotting/att.py`: Generates focused attenuation curves with binned data.
- `plotting/resid.py`: Generates binned residual diagnostic subplots.
- `plotting/sigma.py`: Generates sigma decomposition curves (Total, Tau, Phi).
- `plotting/explain.py`: Generates feature importance and SHAP analysis diagrams.
- `plotting/tables.py`: Generates CSV evaluation tables and metrics.

## Key Visual Improvements
- **Synchronized Logic**: All plotting logic matches the `tabnet_himalaya2.ipynb` notebook exactly.
- **Physical Units**: Parametric plots correctly use inverse scaling to show results in physical units (g).
- **Bold Scatter Points**: Scatter points in evaluation and attenuation plots are enhanced with increased size and opacity for better visibility in reports.
- **Robust Mechanism Mapping**: Implemented a comprehensive rake-angle based mapping for fault mechanisms (Strike-slip, Normal, Thrust).

## Usage
Run the scripts from the project root:
```powershell
python plotting/eda.py
python plotting/eval.py
python plotting/spectra.py
python plotting/att.py
python plotting/resid.py
python plotting/sigma.py
python plotting/explain.py
python plotting/tables.py
```

Outputs are saved in the `plots/` directory and `results/tabnet-himalaya2/tables/`.
