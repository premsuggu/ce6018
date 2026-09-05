# Ground Motion Prediction Using Deep Learning (ce6018)

Predicting earthquake ground motion intensity measures (PGA, PGV, and response spectra SA across multiple periods) from seismic source, path, and site parameters ($M_w$, $R_{jb}$, $V_{s30}$, mechanism).

---

## Datasets Overview

All data files are located in `dataset/`:

1. **NGA-West2 Global Database** (`dataset/Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx`):
   * 21,540 earthquake records across 274 columns (~44 MB).
   * Primary source dataset used for spatial graph construction in Graph Neural Networks (GNN) and global pretraining.
   * Contains station geographic coordinates (`Station Latitude`, `Station Longitude`), enabling distance metrics (Haversine) for graph edges.

2. **Himalayan Regional Dataset** (`dataset/HimData-2.csv`):
   * 773 records, 36 columns (149 earthquake events, 235 stations).
   * Regional target dataset used for regional transfer learning.

3. **India Residuals Dataset** (`dataset/India_ResP.csv`):
   * 588 records, 102 columns (113 earthquake events, 204 stations).

For detailed guidelines on data screening, event-level graph creation, and fast Excel reading, refer to [AGENTS.md](AGENTS.md).

---

## Current Focus & Roadmap

* **Active Phase (Spatial GNN):** Developing an edge-conditioned Graph Neural Network using **PyTorch Geometric** in `src/gnn/` based on [`others/gnn/GNN.ipynb`](others/gnn/GNN.ipynb). Each graph represents an earthquake event; nodes are recording stations and edges are spatial KNN connections.
* **Physics Constraints:** Enforcing seismological priors (distance attenuation decay, magnitude scaling, soil amplification, and mechanism ordering).
* **Plotting Suite:** Universal model evaluation suite in `src/plotting/`.
