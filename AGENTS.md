# AGENTS.md - Ground Motion Prediction (ce6018)

## Project Overview
Earthquake ground motion prediction using deep learning (TabNet, ANN, GAN, VAE, LSTM, BNN). Predicts PGA and spectral accelerations (SA) from source/site parameters (Mw, Rjb, Vs30, etc.).

## Actual Repository Structure
```
src/plotting/          # Universal plotting suite (ONLY active Python source)
src/tabnet/            # TabNet code 
src/gnn/               # Graph Neural Network code
results/               # Model checkpoints (.zip, .pt) + generated plots
dataset/               # NGA-West2 (Excel), Himalaya (CSV)
others/                # Legacy notebooks, training scripts, Optuna trials
docs/                  # Documentation directory (contains legacy documentation)
gnn_nga.ipynb          # GNN training & evaluation pipeline notebook (on NGA-West2)
tabnet_nga.ipynb       # TabNet training & evaluation pipeline notebook (on NGA-West2)
```

## Datasets Guide

The repository houses global and regional ground motion records in `dataset/`:

### 1. Available Datasets
* **NGA-West2 Global Flatfile** (`dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx`):
  - **Scale & Shape:** 21,540 records across 274 columns (~44 MB).
  - **Primary Purpose:** Main source dataset and base for Graph Neural Network (GNN) graph construction.
  - **Key Fields:** Event ID (`EQID`), Station ID (`Station ID  No.`), geographic coordinates (`Station Latitude`, `Station Longitude`), source magnitude (`Earthquake Magnitude`), distances (`Joyner-Boore Dist. (km)`, `ClstD (km)`), site velocity (`Vs30 (m/s) selected for analysis`), mechanism (`Mechanism Based on Rake Angle`), and spectral accelerations (`PGA (g)`, `PGV (cm/sec)`, `T0.010S` to `T20.000S`).
  - **Spatial Coordinates:** Contains station latitudes and longitudes, enabling spatial graph edge construction (Haversine metric).
* **Himalayan Regional Dataset** (`dataset/HimData-2.csv`):
  - **Scale & Shape:** 773 records, 36 columns (149 earthquake events, 235 stations).
  - **Primary Purpose:** Target dataset for regional transfer learning.
  - **Key Fields:** `RSN`, `EQID`, `Station_Code`, `Magnitude`, `Fault_Mechanisc`, `depth`, `Joyner_Boore_Rjb`, `Soil_site_class` (A to E), `PGA`, and spectral periods (`T0.010S` to `T5.000S`).
  - **Note:** Lacks station latitude/longitude coordinates (only station codes).
* **India Residuals Dataset** (`dataset/India_ResP.csv`):
  - **Scale & Shape:** 588 records, 102 columns (113 earthquake events, 204 stations).
  - **Key Fields:** `EvID`, `Stcode`, `M`, `RJB`, `Repi`, `Vs30Sc`, `FM_Type`, `PGA`, `PGV`, spectral accelerations `D_T0.01` to `D_T...`.

### 2. GNN Graph Formulation & Screening Instructions (Reference: `others/gnn/GNN.ipynb`)
For GNN modeling, tabular event-station data is converted into spatial graphs:
* **Graph Entity:** One graph = One earthquake event (`EQID`).
* **Nodes:** Recording stations that captured that specific event.
* **Node Features (8D):** `[Rjb, log_Rjb, Vs30, log_Vs30, Mw, fault_SS, fault_RS, fault_NM]` ($R_{jb}$ clipped at 0.01 to prevent $\ln(0)$).
* **Spatial Edges:** Constructed using K-Nearest Neighbors ($k=4$) on station coordinates (`Station Latitude`, `Station Longitude`) with the spherical Haversine metric.
* **Edge Attributes (3D):** `[ΔRjb, ΔVs30, D_haversine_km]` (undirected graph, mean-reduced).
* **Target Variables:** Natural log $\ln(\text{PSA})$ across periods (`[N, NUM_PERIODS]`) and $\ln(\text{PGA})$ (`[N, 1]`). *Important:* The GNN uses natural log ($\ln$), whereas older TabNet models used $\log_{10}$.
* **Event-Level Filtering:** Only earthquake events with $\ge 4$ valid recording stations are retained (screens down to 269 graphs and 15,264 total station node recordings).
* **Event-Based Data Splitting:** Graph splits must be performed at the **event level** (e.g. 70% train / 15% val / 15% test on unique graphs), NEVER at the station node level, to prevent intra-event spatial data leakage.

### 3. How to Inspect & Explore the Datasets
When writing code or exploring:
* **Always use fast Excel reading:** For the ~44 MB NGA-West2 file, use `pd.read_excel(path, engine='calamine')` (orders of magnitude faster than standard `openpyxl`).
* **Check missing/sentinel values:** Raw earthquake flatfiles contain sentinel values like `-999` for missing depths, fault mechanisms, or spectral periods. Always screen out `-999` and non-positive targets before log transforms.
* **Inspect Event Station Distribution:** Run `df.groupby('EQID').size()` to see station density per event before constructing graph topologies.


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
- `docs/ANN.md`, `docs/BNN.md`, etc. - other model guides (Irrelevant for current work)

## Historical Context 
**Completed:** TabNet transfer learning (NGA-West2 → Himalaya) with physics-informed loss enforcing distance decay, magnitude scaling, and magnitude ordering. Solved scaler mismatch and anchor_loss bugs. Old code archived in `others/` and `docs/tabnet_old/`.

## Future Roadmap 
- **Phase A (GNN):** Build graph construction + spatial convolutions in `src/gnn/` using PyTorch Geometric
- **Phase B (TabNet from scratch):** Testing and training TabNet again (from start) on the available datasets for improving model.

## Agent Guidelines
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
