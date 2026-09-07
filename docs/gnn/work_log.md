# GNN Engineering Work Log

## Milestone: Phase 1 — Modular GNN Engine Implementation

### Date: 2026-09-05

### Objectives Completed:
1. **Repository & Architecture Exploration:**
   * Analyzed all 35 cells of [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb).
   * Verified NGA-West2 Excel structure (21,540 rows × 274 columns).
   * Extracted exact architecture: 2-layer `NNConv` with Edge MLPs, 8D node features, 3D edge attributes, and dual heads (106 PSA periods + 1 PGA).
2. **Implementation of `src/gnn/`:**
   * [`src/gnn/dataset.py`](../../src/gnn/dataset.py): Automated NGA flatfile screening, Haversine KNN graph compilation, event-based splitting, training normalization stats, and PyG DataLoaders.
   * [`src/gnn/model.py`](../../src/gnn/model.py): Exact `SeismicGNN` and `SeismicGNN_3Layer` classes preserving normalization buffers and dual readout heads.
   * [`src/gnn/loss.py`](../../src/gnn/loss.py): `DualMSELoss` and `PhysicsPINNLoss` (synthetic probe scenarios on 3-node ring topology).
   * [`src/gnn/trainer.py`](../../src/gnn/trainer.py): `EarlyStopping`, `train_gnn` training loop with LR scheduler, and `finetune_pinn` fine-tuning engine.
   * [`src/gnn/metrics.py`](../../src/gnn/metrics.py): Test set evaluation, station residual extraction, per-period statistics, and 3-component sigma decomposition ($\sigma_{\text{tot}}, \tau, \phi$).
   * [`src/gnn/__init__.py`](../../src/gnn/__init__.py): Clean module exports with lazy loading.
3. **Unit Tests Implemented & Passing:**
   * `tests/gnn/test_dataset.py`: Verified screening rules, -999 removal, natural log transforms, and strict event-level split isolation. (Passed)
   * `tests/gnn/test_metrics.py`: Verified per-period metrics and 3-component sigma decomposition identity $\sigma_{\text{tot}} = \sqrt{\tau^2 + \phi^2}$. (Passed)
   * `tests/gnn/test_model.py` and `tests/gnn/test_loss.py`: Created with pytest skips when PyG is absent.
4. **Documentation Created in `docs/gnn/`:**
   * `docs/gnn/README.md`: High-level overview and index.
   * `docs/gnn/graph_formulation.md`: Graph topology, Haversine metric, and screening.
   * `docs/gnn/model_architecture.md`: In-depth breakdown of `NNConv`, Edge MLPs, and buffers.
   * `docs/gnn/pinn_calibration.md`: Physics loss formulation and synthetic probes.
   * `docs/gnn/work_log.md`: Work log.

### Next Steps (Phase 2 & 3):
* Refactor `src/plotting/` to provide clean, decoupled visualizers for GNN outputs.
* Build `gnn_nga.ipynb` master notebook in the root workspace.
* Request user permission for installing `torch_geometric` to execute full integration testing and notebook training.

---

## Milestone: Attenuation Curve Plotting Bug Diagnosis & Reference Standard Implementation

### Date: 2026-09-06

### Objectives Completed:
1. **Diagnosis of Attenuation Curve Underprediction Illusion:**
   * Proved that the Seismic GNN model was **not underfitting** ($R^2 = 0.895$ for PSA, $0.835$ for PGA, ln-scale bias $-0.0128$).
   * Uncovered root causes:
     - Parametric curves evaluated at stiff rock ($V_{s30} = 760\text{ m/s}$) whereas $96.6\%$ of empirical recordings for $M_w \in [7, 8)$ are on soil (median $V_{s30} \approx 375\text{ m/s}$).
     - Model evaluated with `fault_SS = 1` while $43.2\%$ of records are Reverse faulting events with higher stress drops and hanging-wall amplification.
     - Synthetic probe evaluation set edge attributes `ea = 0`, mapping to $-0.8$ standard deviations below dataset baseline instead of zero-mean normalized inputs (`e_mean`).
   * Proved model-data consistency: when evaluated at median soil ($V_{s30} = 375\text{ m/s}$), GNN prediction ($0.1597\text{ g}$) matches empirical data median ($0.1601\text{ g}$) within $0.0004\text{ g}$.
2. **Implementation of Reference-Style 3-Column Attenuation Plots:**
   * Rewrote [`src/plotting/attenuation.py`](../../src/plotting/attenuation.py) to match [`others/attenuation_ref.jpeg`](../../others/attenuation_ref.jpeg):
     - Stratified by 3 site classes ($V_{s30} < 360$, $360\text{--}700$, $> 700\text{ m/s}$) evaluated at $270$, $480$, and $760\text{ m/s}$.
     - 4 spectral period rows ($T = 0.01\text{s}, 0.10\text{s}, 0.50\text{s}, 1.00\text{s}$) for PSA and a 3-panel layout for PGA.
     - Open circle markers binned by $M_w \in (5, 6], (6, 7], (7, 8]$ and median curves for $M_w = 5.5, 6.5, 7.5$.
     - Used `e_mean` baseline for realistic synthetic network response.
3. **Reference Notebook Bug Annotation:**
   * Added prominent explanatory comment banners to Cells 14 and 15 of [`others/gnn/GNN.ipynb`](../../others/gnn/GNN.ipynb) documenting the plotting bug without modifying executable code.
4. **Notebook & Artifact Regeneration:**
   * Updated Cell 10 in [`gnn_nga.ipynb`](../../gnn_nga.ipynb).
   * Regenerated and verified official figures:
     - [`results/plots/gnn/04_attenuation_psa.png`](../../results/plots/gnn/04_attenuation_psa.png)
     - [`results/plots/gnn/05_attenuation_pga.png`](../../results/plots/gnn/05_attenuation_pga.png)
5. **Quality Assurance:**
   * Ran full pytest suite: 13/13 tests passed.

---

## Milestone: Execution Control (`RETRAIN` Flag) & Checkpoint Loader

### Date: 2026-09-07

### Objectives Completed:
1. **Added `RETRAIN` Control Flag in `gnn_nga.ipynb`:**
   * Defined `RETRAIN = False` at the top of Cell 1 alongside `MODELS_DIR = "results/models/gnn"` and `CHECKPOINT_PATH`.
   * Cell 5 checks if a pre-trained model exists at `CHECKPOINT_PATH` and sets `should_train = RETRAIN or (not existing_model_found)`.
   * When `RETRAIN = False` and `seismic_gnn.pt` exists, model weights are loaded directly into `model` and `ft_model`.
   * Cells 6 (baseline training) and 7 (PINN fine-tuning) check `should_train` and are skipped when `RETRAIN = False`, displaying the saved loss curve instead.
   * Cell 8 and subsequent plotting cells (Cells 9–16) run directly with the loaded pre-trained model.
   * If `RETRAIN = False` but no checkpoint is found (or `RETRAIN = True`), the notebook automatically falls back to retraining from scratch.
2. **Modular Checkpoint Loader in `src/gnn/model.py`:**
   * Implemented `load_seismic_gnn(checkpoint_path, device, hidden1, hidden2)` to cleanly load models and normalization buffers with one call.
   * Exported in `src/gnn/__init__.py`.
3. **Unit Testing & QA:**
   * Added `test_load_seismic_gnn` in `tests/gnn/test_model.py`.
   * Verified all 14 unit tests pass (`python -m pytest tests/ -v`).
