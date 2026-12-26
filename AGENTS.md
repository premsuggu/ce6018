# AGENTS.md - Ground Motion Prediction (ce6018)

## Project Overview
Earthquake ground motion models (GMMs) with deep learning. Two current model families, **TabNet**
and an edge-conditioned **GNN** (`NNConv`), predict ln PGA and ln PSA at 90 periods (0.01–4 s)
from Rjb, Vs30, Mw and fault mechanism. Both are trained on NGA-West2 and transferred to the
Himalaya (`dataset/India_ResP.csv`) under one shared, physics-informed protocol.

## Repository Structure
```
src/common/        # SHARED: features & PSA periods, data cleaning, event splits, GMM physics rules
src/evaluation/    # SHARED: metrics (ln units, two R² definitions), mixed-effects sigma, physics audit
src/pipelines/     # nga.py / himalaya.py: tuning, training, scoring (same protocol for both models)
                   # predictors.py / artifacts.py: uniform predict interface, checkpoint loaders
src/tabnet/        # TabNet: dataset (log10 targets), model I/O, physics adapter, trainers (incl. transfer)
src/gnn/           # GNN: graph building, SeismicGNN, physics adapter, trainers (incl. transfer)
src/plotting/      # comparison.py (model-agnostic, preferred) + older per-model plots + legacy CLI
tests/             # pytest suite mirroring src/ (+ integration audit of saved checkpoints)
results/models/v2/ # current checkpoints: tabnet_nga.zip, gnn_nga.pt, tabnet_him.zip, gnn_him.pt
results/comparison/, results/splits/, results/tuning/, results/plots/v2/
dataset/           # NGA-West2 (Excel), India_ResP (CSV, used for Himalaya), HimData-2 (CSV, legacy)
docs/comparison/   # protocol, physics constraints, results, work log  (start here)
docs/gnn/, docs/tabnet/  # model-specific documentation and work logs
others/            # untracked legacy notebooks (GNN.ipynb, tabnet_old/, ...)
tabnet_nga.ipynb, gnn_nga.ipynb, tabnet_him.ipynb, gnn_him.ipynb, compare_models.ipynb
```

## Datasets Guide
* **NGA-West2** (`dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx`): 21,540 records,
  274 columns. Read with `pd.read_excel(path, engine='calamine')`. After screening
  (`src/common/data.py::clean_nga`): **15,477 records, 403 events**.
  Mechanism codes (`Mechanism Based on Rake Angle`): **0 = strike-slip, 1 = normal, 2 = reverse,
  3 = reverse-oblique, 4 = normal-oblique** (→ SS / NM / RS / RS / NM). `-999` = missing.
* **India_ResP** (`dataset/India_ResP.csv`): **the Himalayan target dataset** (more periods than
  HimData-2). 588 records, 113 events; 90 periods `D_T0.01`…`D_T4` (renamed to `T0.010S`…), PGA in g;
  no station coordinates; Vs30 only as class (A/B/C → 1500 / 1067.7 / 523.1 m/s); 94 % thrust.
  After screening: 587 records (one has no site class).
* **HimData-2** (`dataset/HimData-2.csv`): 773 records, legacy; not used by current pipelines.

## Key Commands
```bash
python -m src.pipelines.nga --model all --trials 20   # NGA: tune, train (2 stages + physics), test
python -m src.pipelines.himalaya --model all           # India: 5-fold CV + final regional models
python -m pytest tests                                 # unit + integration (audits saved checkpoints)
```
Notebooks load the saved artifacts (`RETRAIN = False`) and regenerate figures in `results/plots/v2/`.

## Critical Gotchas
1. **Use the shared modules.** Features, cleaning, splits, physics and metrics live in `src/common` and
   `src/evaluation`; do not re-implement them per model (that is how the GNN fault-code bug arose).
2. **TabNet targets are log10, GNN targets are ln**; predictors (`src/pipelines/predictors.py`) always
   return ln. All reported metrics are ln (log10 RMSE given alongside).
3. **Splits are by event** and saved in `results/splits/`; never split by record.
4. **Transfer models keep the source (NGA) normalisation** (inputs, edges and targets) so they start at
   the NGA predictions.
5. **GNN graphs** link stations by (Rjb, Repi) for both datasets (India has no coordinates); single-station
   events are edgeless graphs. NNConv memory scales with hidden1 × hidden2 × edges (4 GB GPU: batch ≤ 16).
6. **pytorch-tabnet**: `virtual_batch_size` is set on the instance before `_set_network()` and stored in
   the metadata JSON. Physics probes run the network in eval mode (Ghost BatchNorm).
7. No requirements file: torch, torch-geometric, pytorch-tabnet, scikit-learn, pandas, numpy, matplotlib,
   python-calamine, optuna, nbformat/nbconvert (notebooks).
8. `src/plotting/config.py` + `run_plots.py` are a **legacy** CLI (record-level split, old model zoo);
   they do not evaluate the v2 models.

## Physics Constraints (enforced for every model; see docs/comparison/physics_constraints.md)
Zero-margin hinges on synthetic probes, identical for TabNet and GNN (`src/common/physics.py`):
P1 ∂lnY/∂lnR ≤ 0 · P2 ∂²lnY/∂(lnR)² ≤ 0 (**concave** in log-log: near-source saturation + anelastic
attenuation) · P3 ∂lnY/∂M ≥ 0 · P4 ∂²lnY/∂M² ≤ 0 for M ≥ 6 · P5 magnitude gap non-decreasing with R ·
P6 ∂lnY/∂lnVs30 ≤ 0 where site response is linear · P7 PSA(0.01 s) ≈ PGA.
Fault-mechanism ordering is **not** constrained (empirical, not physics).

## Documentation Reference
- `docs/comparison/`: README (results), protocol, physics_constraints, work_log
- `docs/gnn/`, `docs/tabnet/`: model-specific guides and work logs
- `docs/report.md`: October 2026 audit that motivated the v2 rework
- `docs/legacy_docs/`: older model zoo (ANN, BNN, ...), not relevant to current work

## Historical Context
v1 (to Oct 2026): separate TabNet and GNN pipelines with different splits, metrics and physics losses;
a GNN fault-code shift, a TabNet magnitude-loss bug and non-physical margins/fault ordering (see
docs/report.md §14). v2 (Dec 2026): shared protocol, corrected encoding, GMM-only physics, tuned models,
5-fold CV for the Himalaya.

## Agent Guidelines

### Code Quality & Maintenance
- Ensure the codebase is well-maintained and follows best practices in terms of modularity, readability, documentation, and performance.
- Always use best practices for code quality, including but not limited to:
    - Code reviews before merging changes
    - Static analysis tools for linting and type checking
    - Adherence to established coding standards and conventions
- Use coding examples wherever necessary to explain concepts in a simple and understandable way.

### Planning & Implementation Process
- **Before starting any task:** Always propose a detailed implementation plan and obtain explicit approval before proceeding.
- **Implementation plan must include:**
    - Clear description of the task objectives and scope
    - All technical details (algorithms, data structures, design patterns)
    - Complete list of dependencies, libraries, and frameworks that will be used
    - Important code snippets or pseudocode to illustrate the approach
    - Estimated timeline and potential risks or challenges
    - After each implementation step, provide a summary of the changes made and any relevant code snippets or examples to illustrate the modifications.

### Testing & Quality Assurance
- After completing any task, ensure the code is properly tested with:
    - Unit tests for individual components and functions
    - Integration tests to verify interactions between modules
    - All tests should pass before considering a task complete
- **Important:** Never create test or debug related files in the root directory. All test files must be placed in the `tests/` directory with appropriate subdirectories matching the source structure.

### Version Control & Deployment
- **Never push code to git independently.** Only push code to git after obtaining explicit approval from the user.
- Wait for user confirmation at each milestone before committing changes to the repository.

### Documentation Standards
- After each completed task, update the documentation to reflect all changes made to the codebase.
- Provide documentation in a modular way:
    - High-level documentation explaining overall concepts and workflows
    - Detailed explanations with in-depth technical details
    - All documentation should be placed in the `docs/` directory with clear organization
    - Explanatory docs and work logs shall be maintained separately in modular way.
- Always include references to relevant code snippets in the documentation.
- Provide both conceptual explanations and practical examples to help users understand the codebase better. Provide clear explanations such that even a new developer can understand the codebase and its functionality.
- I have created separate directories for GNN and TabNet documentation in the `docs/` folder. This is where we will maintain all the relevant documentation for these components.

### Communication & Clarification
- Never assume anything about requirements or implementation details.
- Always ask for clarifications if any requirements, specifications, or details are unclear.
- Request explicit approval before making architectural decisions or significant changes.

### Dependency Management
- Never install unnecessary packages or libraries in the system without explicit user permission.
- If you have installed packages without prior permission, immediately inform the user with:
    - A list of packages that were installed
    - Reasons why they were needed
    - A request for permission to keep or remove them
- Follow up accordingly based on user feedback.

### Privilege & Capability Limitations
- If you lack the necessary privileges to perform any task, inform the user immediately.
- Provide a detailed explanation of:
    - What task requires elevated privileges
    - Why those privileges are needed
    - Step-by-step instructions for the user to complete the task manually
