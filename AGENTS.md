# AGENTS.md - Ground Motion Prediction (ce6018)

## Project Overview
Earthquake ground motion prediction using deep learning (TabNet, ANN, GAN, VAE, LSTM, BNN). Predicts PGA and spectral accelerations (SA) from source/site parameters (Mw, Rjb, Vs30, etc.).

## Actual Repository Structure (verified)
```
src/plotting/          # Universal plotting suite (ONLY active Python source)
results/               # Model checkpoints (.zip, .pt) + generated plots
dataset/               # NGA-West2 (Excel), Himalaya (CSV)
others/                # Legacy notebooks, training scripts, Optuna trials
tabnetv2/              # More Optuna trials + model artifacts
docs/                  # Architecture guides (ANN, TabNet, PINN, Plotting, etc.)
```

## Key Commands

### Run plotting suite (evaluates any model)
```bash
# 1. Edit src/plotting/config.py:
#    ACTIVE_MODEL_PATH = 'results/models/tabnet/source_model.zip'
#    MODEL_TYPE = 'tabnet'   # tabnet, ann, lstm, gan, bnn, cgan, vae, cvae, pca_ann
#    DATASET_TYPE = 'nga'    # nga, him

# 2. Run all plots:
python src/plotting/run_plots.py

# 3. Or individual plots:
python src/plotting/spectra.py
python src/plotting/resid.py
python src/plotting/att.py
python src/plotting/explain.py
```

### Model checkpoints location
- TabNet source: `results/models/tabnet/source_model.zip`
- TabNet transfer: `results/models/tabnet/final_transfer_model.zip`
- ANN: `results/models/ann/ann_model.pt`
- More in `tabnetv2/` and `others/current/`

## Verified Dependencies (from config.py imports)
- `pytorch-tabnet`, `torch`, `torch-geometric` (for GNN)
- `scikit-learn`, `pandas`, `numpy`, `matplotlib`
- `shap`, `python-calamine` (fast Excel), `optuna`

## Critical Gotchas

1. **No requirements.txt/pyproject.toml** - install from imports in `src/plotting/config.py`
2. **src/tabnet/ and src/gnn/ are EMPTY** - training code is in `others/` notebooks (`him_tabnet.ipynb`, `tabnet_src.ipynb`, GNN.ipynb)
3. **README.md describes planned structure** - does not match actual code layout
4. **Plotting expects specific model interfaces** - see `config.py:144-276` for supported `MODEL_TYPE` values and loading logic
5. **Transfer models need NGA scaler** - `config.py:113-120` shows special handling for Himalaya transfer models
6. **Windows paths in config.py** - uses backslashes (`results\\tabnet\\source_model.zip`)

## Physics Constraints (must preserve in any new model)
- Distance decay: monotonic decrease + convex curvature in log-log
- Magnitude scaling: monotonic increase + concave curvature (saturation)
- Near-field pairwise magnitude ordering

## Documentation Reference
- `docs/PLOTTING.md` - plotting suite usage
- `docs/TABNET.md` - TabNet transfer learning workflow
- `docs/physics_finetuning_guide.md` - PINN loss details (anchor + physics regularization)
- `docs/ANN.md`, `docs/BNN.md`, etc. - other model guides

## Historical Context (from AGENT.md)
**Completed:** TabNet transfer learning (NGA-West2 → Himalaya) with physics-informed loss enforcing distance decay, magnitude scaling, and magnitude ordering. Solved scaler mismatch and anchor_loss bugs. Old code archived in `others/` and `docs/tabnet_old/`.

## Future Roadmap (from AGENT.md)
- **Phase A (GNN):** Build graph construction + spatial convolutions in `src/gnn/` using PyTorch Geometric
- **Phase B (TabNet from scratch):** Implement `GhostBatchNorm`, `Sparsemax/Entmax`, `AttentiveTransformer`, `FeatureTransformer` in `src/tabnet/`

## Agent Instructions (from AGENT.md)
1. **Don't use old pytorch-tabnet wrapper** - only for reference
2. **Write native PyTorch** (PyTorch Geometric for GNN)
3. **Preserve physics constraints** - distance decay, magnitude scaling must be supported in new architectures