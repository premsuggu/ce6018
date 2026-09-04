# Agent Guide: Ground Motion Prediction Pipeline (ce6018)

Welcome! If you are an AI agent or a developer jumping into this repository, this document will help you understand the project's structure, what has been accomplished so far, and the roadmap for what we are building next.

## Project Goal
This project focuses on **Ground Motion Modeling**—predicting earthquake properties like Peak Ground Acceleration (PGA) and Spectral Accelerations (SA) based on source and site parameters (e.g., Earthquake Magnitude $M_w$, Joyner-Boore Distance $R_{JB}$, Vs30 proxy). 

## 1. What Has Been Done (Historical Context)
We previously built a transfer learning pipeline using the `pytorch-tabnet` library:
* **Source Model (NGA-West2):** We trained a TabNet model on a large generic earthquake dataset (NGA-West2) using a custom **Physics-Informed Loss**. This loss generated synthetic probes to mathematically enforce physical rules, such as distance decay, magnitude scaling, and near-field pairwise magnitude ordering.
* **Transfer Model (Himalaya):** We transferred the NGA-trained model to a much smaller, domain-specific Himalayan dataset. We successfully solved major scaler mismatch bugs and `anchor_loss` anchoring bugs (which were dragging the model to make out-of-distribution predictions).
* **Cleanup:** The original implementation was heavily refactored. The old TabNet notebooks and files have been documented (see `docs/tabnet_old/README.md`) and moved to `others/` to make room for our new, scratch-built architectures.

## 2. Repository Structure

Here is the current layout of the active working directories:

* **`dataset/`**: Contains the datasets used for training (e.g., NGA-West2 flatfile, Himalayan dataset).
* **`docs/`**: Project documentation, including legacy architecture documentation (`docs/tabnet_old`).
* **`src/`**: The core source code directory where our new implementations will live.
  * **`src/plotting/`**: Utility scripts for visualizing ground motion data, attenuation curves, parametric spectra, and residuals.
  * **`src/tabnet/`** *(In Progress)*: Dedicated to our custom, from-scratch PyTorch implementation of TabNet.
  * **`src/gnn/`** *(In Progress)*: Dedicated to our Graph Neural Network (GNN) implementation using PyTorch Geometric.
* **`others/`**: Legacy files, archived notebooks, and old scripts from the previous `pytorch-tabnet` wrapper phase.

## 3. What We Are Doing Next
We are moving away from wrapper libraries to gain complete, granular control over our models and how physics constraints are injected into the learning process.

### Phase A: Graph Neural Networks (`src/gnn`)
Ground motion is inherently spatial. We are designing a GNN pipeline using PyTorch Geometric.
* **Why:** Earthquakes can be modeled as graphs where nodes are recording stations for a single event, and edges encode spatial proximity/distance. GNNs naturally enforce distance decay (attenuation) through message-passing mechanisms, embedding our physical constraints directly into the network structure.
* **What to build:** Graph construction logic (`dataset.py`) to convert tabular data into `torch_geometric.data.Data` objects, followed by spatial convolution layers.

### Phase B: TabNet from Scratch (`src/tabnet`)
We are building a custom TabNet architecture purely in PyTorch. 
* **Why:** This gives us direct access to the internal Attention Masks and Feature Transformers, allowing us to natively integrate physics loss inside the forward/backward passes without hacking around a third-party training loop.
* **What to build:** `GhostBatchNorm`, `Sparsemax/Entmax`, `AttentiveTransformer`, and `FeatureTransformer` modules.

## Agent Instructions
When assisting the user in this repository:
1. **Be mindful of the cleanup:** Do not attempt to use or import the old `pytorch-tabnet` wrapper code unless explicitly requested for reference.
2. **Prioritize Native PyTorch:** Write all new model code in pure PyTorch (and PyTorch Geometric for GNNs).
3. **Reference the Physics constraints:** Keep in mind that distance decay and magnitude scaling are critical. Any new model architecture built here must eventually support custom physics regularization.
