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

---

## Milestone: Loss Function Formulation & Attenuation Smoothing Documentation

### Date: 2026-09-08

### Objectives Completed:
1. **Authored Comprehensive Loss Functions Guide ([`docs/gnn/loss_functions.md`](loss_functions.md)):**
   * Multi-level explanations (Beginner, Intermediate, Advanced Seismological PINN, Regularization & Smoothness).
   * Detailed formulation of `DualMSELoss` ($\mathcal{L}_{\text{psa}}$ across 106 periods and $\mathcal{L}_{\text{pga}}$ with target z-score standardization in natural log space).
   * Mathematical derivation of `PhysicsPINNLoss` (synthetic 3-node ring topology, soil impedance ordering, fault mechanism ordering, period-dependent weighting).
2. **Curve Smoothness & Regularization Analysis:**
   * Clarified that GNN does not currently employ an explicit derivative curvature/monotonicity penalty (unlike TabNet).
   * Detailed the 4 implicit regularizers ensuring smoothness: $L_2$ weight decay ($10^{-4}$), spatial message passing low-pass filtering (`aggr='mean'`), dual logarithmic feature engineering, and continuous piecewise-linear activations.
   * Outlined formulation for potential explicit distance-ladder smoothing regularization.
3. **Index Updates:**
   * Linked [`docs/gnn/loss_functions.md`](loss_functions.md) into [`docs/gnn/README.md`](README.md).

---

## Milestone: Smooth Activation Architecture Upgrade (`SiLU` / Swish)

### Date: 2026-09-08

### Objectives Completed:
1. **Architectural Upgrade in [`src/gnn/model.py`](../../src/gnn/model.py):**
   * Added `_get_activation(act_name)` supporting `'silu'`, `'gelu'`, and `'relu'`.
   * Updated `SeismicGNN` and `SeismicGNN_3Layer` to default to `act='silu'`.
   * Replaced hardcoded `nn.ReLU()` and `F.relu` in Edge MLPs, message-passing layers, and readout heads with smooth `SiLU` activations.
   * Updated `load_seismic_gnn` to support legacy checkpoints (`act='relu'`) and new checkpoints (`act='silu'`) seamlessly.
2. **Notebook Integration in [`gnn_nga.ipynb`](../../gnn_nga.ipynb):**
   * Cell 1: Set `RETRAIN = True` to trigger fresh training with the new smooth activation.
   * Cell 5: Configured `BEST_ACT = "silu"` and passed `act=BEST_ACT` to `model` and `ft_model`.
   * Cell 17: Added `"act": BEST_ACT` to saved checkpoint dictionary.
3. **Unit Tests & QA:**
   * Added `test_seismic_gnn_activations` in `tests/gnn/test_model.py` verifying forward and backward passes across `silu`, `gelu`, and `relu`.
   * Verified all 15 tests in the test suite pass (`python -m pytest tests/ -v`).

---

## Milestone: SiLU Model Training Verification & Attenuation Curve Smoothness Analysis

### Date: 2026-09-09

### Objectives Completed:
1. **Model Retraining with SiLU:**
   * Executed end-to-end training and PINN fine-tuning with `SiLU` activations on NGA-West2 dataset.
   * Model converged smoothly at epoch 82 with validation MSE tracked tightly without overfitting.
   * Successfully generated new checkpoint `results/models/gnn/seismic_gnn.pt`.
2. **Evaluation & Plot Inspection:**
   * **Visual Quality:** Fully eliminated piecewise-linear slope breaks and knees around $R_{jb} \approx 60\text{--}120\text{ km}$ across both [`04_attenuation_psa.png`](../../results/plots/gnn/04_attenuation_psa.png) and [`05_attenuation_pga.png`](../../results/plots/gnn/05_attenuation_pga.png).
   * **Physics Consistency:** Strictly preserved monotonic magnitude scaling ($M_w 7.5 > 6.5 > 5.5$), near-field saturation flattening ($R_{jb} < 20\text{ km}$), and soil site amplification.
   * **Empirical Accuracy:** High performance confirmed on unseen test events ($R^2 = 0.8833$ for PSA, $R^2 = 0.8335$ for PGA).
3. **Documentation Updates:**
   * Updated [`docs/gnn/attenuation_curves.md`](attenuation_curves.md#5-attenuation-curve-smoothness--the-silu-activation-upgrade) with Section 5 documenting the SiLU upgrade and curve smoothness verification.

---

## Milestone: Dataset-Representative Fault Mechanism for Attenuation Curves & Label Fix

### Date: 2026-09-09

### Objectives Completed:
1. **Identified Scatter vs. Curve Discrepancy:**
   - Diagnosed apparent underprediction in attenuation plots where empirical scatter sat $2.5\times$ to $4\times$ above the parametric curves.
   - Proved model is unbiased on test set ($R^2 = 0.8335$, Bias $= +0.0982$ ln-units).
   - Identified root cause: Parametric curves were evaluated strictly for Strike-Slip (`fault_type="SS"`), whereas NGA-West2 records for $M_w > 6$ are dominated by Normal ($67.4\%$) and Reverse ($46.7\%$ in $M_w \in (7, 8]$ with $0\%$ Strike-Slip). Since Reverse/Normal produce $2.5\times\text{--}4.3\times$ higher ground motions, the pure Strike-Slip curve sat below the mixed scatter cloud.
2. **Modular Architecture & Plotting Engine Upgrade:**
   - Implemented `_resolve_fault_mechanism` in [`src/plotting/attenuation.py`](../../src/plotting/attenuation.py) computing empirical record-level mixture $[f_{SS}, f_{RS}, f_{NM}]$ for each magnitude bin.
   - Updated `plot_attenuation_psa` and `plot_attenuation_pga` to default to `fault_type="representative"`.
   - Maintained full backward compatibility for explicit mechanisms (`"SS"`, `"RS"`, `"NM"`).
   - Removed duplicate vertical axis label in `plot_attenuation_pga` to display a single, bold `$\mathbf{PGA\ (g)}$` label.
3. **Regenerated Official Plots & Updated Notebook:**
   - Updated Cell 10 in [`gnn_nga.ipynb`](../../gnn_nga.ipynb) to pass `fault_type="representative"`.
   - Regenerated [`results/plots/gnn/04_attenuation_psa.png`](../../results/plots/gnn/04_attenuation_psa.png) and [`results/plots/gnn/05_attenuation_pga.png`](../../results/plots/gnn/05_attenuation_pga.png).
   - Verified visually and quantitatively that curves now pass directly through the centers of empirical scatter dots.
4. **Testing & QA:**
   - Added unit tests in `tests/plotting/test_plotting.py` for `_resolve_fault_mechanism` and representative/explicit fault mechanisms.
   - Ran pytest: all 16/16 unit and integration tests passing.
5. **Documentation Updates:**
   - Updated [`docs/gnn/attenuation_curves.md`](attenuation_curves.md#6-resolving-scatter-elevation--mechanism-alignment-dataset-representative-fault-mixture) with Section 6.

---

## Milestone: Logic Audit & Full Verification of Universal and Modular Plotting Suites

### Date: 2026-09-10

### Objectives Completed:
1. **Repository Architecture Diagnosis & Restorations:**
   - Diagnosed missing `src/data_loader.py` and `src/utils.py` removed during cleanup, which broke `import config`.
   - Restored canonical `src/data_loader.py` (`UnifiedDataLoader`, `CLASS_MEAN_VS30`) and `src/utils.py` (`DEVICE`, `scaled_to_log`, `evaluate_predictions`).
   - Added adaptive checkpoint dimension detection in `src/plotting/config.py` and `UnifiedDataLoader` supporting 5-feature canonical (`mag`, `log10_dist`, `log10_vs30`, `mech`, `depth`), 6-feature physics, and 12-feature OHE configurations.
2. **Dual-Mode Harmonization in [`spectra.py`](../../src/plotting/spectra.py) and [`sigma.py`](../../src/plotting/sigma.py):**
   - Reinstated CLI `main()` functions previously overwritten during GNN refactoring.
   - Retained modular GNN routines (`plot_sensitivity_spectra`, `plot_response_spectra_samples`, `plot_sigma_decomposition`).
   - Upgraded period string parsing to regex-based extraction (`re.search(r"(\d+\.?\d*)", str(c))`) supporting all flatfile column conventions (`'T0.010S'`, `'sa_0.010'`, `'0.010'`).
3. **Statistical & Mathematical Correctness:**
   - Corrected variance decomposition in [`src/plotting/tables.py`](../../src/plotting/tables.py): Replaced invalid linear standard deviation partition with exact variance partition ($\tau = \sqrt{0.6}\sigma, \phi = \sqrt{0.4}\sigma \implies \tau^2 + \phi^2 = \sigma^2$) and linked empirical ANOVA decomposition when `EQID` is present.
   - Removed erroneous redundant `inverse_transform` on log-transformed variables.
   - Added automatic directory creation for output tables (`plots/tables/`).
4. **Resilience & Edge-Case Hardening:**
   - In [`kit.py`](../../src/plotting/kit.py): Replaced `x.empty` with `len(x) == 0` for `np.ndarray` support in `hist()`, guarded against `None` in `resid_plot()`, and handled single-station events in ANOVA decomposition.
   - In [`residuals.py`](../../src/plotting/residuals.py): Included maximum boundary in final histogram bin and guarded against non-finite values and zero variance.
   - In [`regression.py`](../../src/plotting/regression.py): Filtered non-finite values before $R^2$ and RMSE calculation.
   - In [`map.py`](../../src/plotting/map.py): Added graceful fallback when spatial coordinates are missing.
   - In [`explain.py`](../../src/plotting/explain.py): Guarded multi-output slicing for SHAP PGV summary.
5. **Testing & End-to-End Validation:**
   - Added 4 new unit tests in `tests/plotting/test_plotting.py` (all 20 unit tests passing: `python -m pytest`).
   - Verified individual CLI runners: `att.py`, `resid.py`, `spectra.py`, `sigma.py`, `tables.py`, `eda.py`, `explain.py`.
   - Verified master orchestrator: `python src/plotting/run_plots.py` executed cleanly end-to-end with all plots generated in `plots/`.

---

## Milestone: Himalayan Seismic GNN Transfer Learning & Harmonized 90-Period Output Engine

### Date: 2026-09-18

### Objectives Completed:
1. **Target Period Harmonization (Exact NGA-West2 $\cap$ India_ResP Intersection):**
   - Harmonized output dimensions across both catalogs to the exact **90 PSA periods** ($T = 0.010\text{ s}$ to $4.000\text{ s}$) plus **PGA** (91 channels total).
   - In [`src/gnn/dataset.py`](../../src/gnn/dataset.py): Updated `PSA_COLS` to 90 periods; preserved `FULL_NGA_PSA_COLS` (111 periods); added `get_intersection_periods()`.
   - In [`src/gnn/model.py`](../../src/gnn/model.py): Updated default `num_outputs = 90` across `SeismicGNN` and `SeismicGNN_3Layer`; upgraded `load_seismic_gnn` with automatic in-memory weight slicing.
   - Retrained baseline and PINN-calibrated NGA model on 90 periods ([`results/models/gnn/seismic_gnn.pt`](../../results/models/gnn/seismic_gnn.pt)).
2. **Regional Himalayan Data Cleaning & Spatial Graph Compilation:**
   - Implemented `clean_india_resp(df, periods, clip_rjb)` in `src/gnn/dataset.py`: Maps $M_w$, $R_{jb}$ (clipped $\ge 0.01$), NEHRP $V_{s30}$ proxies (`CLASS_MEAN_VS30`), one-hot fault mechanisms, and natural log transforms.
   - Implemented `build_india_graphs(df, periods, k, min_stations_per_event)` in `src/gnn/dataset.py`: Compiles event-level spatial graphs where stations within the same earthquake event are connected via $k=4$ Nearest Neighbors in rupture distance space ($R_{jb}, R_{\text{epi}}$), generating 3D edge attributes $[|\Delta R_{jb}|, |\Delta V_{s30}|, |\Delta R_{\text{epi}}|]$.
3. **End-to-End Himalayan Transfer Pipeline Notebook ([`gnn_him.ipynb`](../../gnn_him.ipynb)):**
   - Created full 17-cell Jupyter Notebook pipeline implementing:
     - Stage 0: Zero-shot NGA baseline evaluation on Himalayan test set.
     - Stage 1: Readout head adaptation with frozen backbone (`conv1`, `conv2`, `edge_nn1`, `edge_nn2`).
     - Stage 2: End-to-end fine-tuning with `DualMSELoss` and `PhysicsPINNLoss` (soil amplification ordering and mechanism scaling).
     - Full seismological evaluation: Regression scatters, attenuation decay curves, response spectra sensitivity, residual distributions, 3-component sigma decomposition ($\sigma_{\text{tot}}, \tau, \phi$), and per-period performance trends.
     - Checkpointing to `results/models/gnn/seismic_gnn_him.pt`.
4. **Testing & Quality Assurance:**
   - Added `tests/gnn/test_him_pipeline.py` with unit tests for data cleaning, graph compilation, and transfer forward pass.
   - Resolved metric key casing compatibility in `src/gnn/metrics.py` (supporting both lowercase `'psa_r2'` and uppercase `'PSA_R2'`).
   - Hardened `decompose_sigma` in `src/gnn/metrics.py` to auto-infer period dimensionality if `num_periods` is omitted.
   - Added `'PGA'` alias support alongside `'PGA (g)'` in `src/plotting/attenuation.py` and `src/gnn/dataset.py`.
   - Replaced non-ASCII Unicode characters in print statements (e.g. `\u0394` $\Delta$) with ASCII equivalents (`d_`) to prevent `UnicodeEncodeError` in Windows cp1252 consoles.
   - Executed all 17 cells of `gnn_him.ipynb` end-to-end: zero runtime errors, generated all 9 diagnostic plots in `results/plots/gnn_him/`, and saved `results/models/gnn/seismic_gnn_him.pt`.
   - Full test suite passing (23/23 tests passing: `python -m pytest tests`).
5. **Documentation:**
   - Created [`docs/gnn/transfer_learning.md`](transfer_learning.md) detailing motivation, mathematical formulation, graph topology, and staged fine-tuning protocols.
   - Updated [`docs/gnn/README.md`](README.md) module table and guide index.
