# Seismic Graph Neural Network (GNN)

**SeismicGNN** treats each earthquake as a graph: stations are nodes, linked to their nearest
neighbours, and two edge-conditioned convolutions (`NNConv`) let each station's prediction use
its neighbours' source-site context. Two readout heads predict ln PSA (90 periods, 0.01–4 s) and
ln PGA.

Since v2 (Dec 2026) the GNN shares its data, split, physics rules, metrics and training
protocol with TabNet. Start with [docs/comparison/](../comparison/README.md) for results and
the protocol.

## Source code (`src/gnn/`)

| Module | Responsibility | Key symbols |
|---|---|---|
| [`dataset.py`](../../src/gnn/dataset.py) | GNN columns on the shared cleaners, graph construction, event-split partitioning, normalisation | `clean_nga_flatfile`, `clean_india_resp`, `build_graphs`, `split_graphs_by_events`, `compute_normalization_stats` |
| [`model.py`](../../src/gnn/model.py) | `NNConv` architectures, checkpoint save/load (architecture inferred from weights) | `SeismicGNN`, `SeismicGNN_3Layer`, `save_gnn_checkpoint`, `load_seismic_gnn` |
| [`loss.py`](../../src/gnn/loss.py) | data loss, L2-SP anchor, physics adapter onto the shared rules | `DualMSELoss`, `AnchorLoss`, `PhysicsPINNLoss`, `gnn_scenario_fn` |
| [`trainer.py`](../../src/gnn/trainer.py) | generic loop (optional physics / anchors / parameter groups), stage-2 fine-tune, regional transfer | `train_gnn`, `finetune_pinn`, `train_gnn_transfer` |
| [`metrics.py`](../../src/gnn/metrics.py) | record-aligned predictions, legacy metric helpers, mixed-effects σ | `predict_gnn`, `evaluate_gnn`, `compute_residuals`, `decompose_sigma` |

Pipelines: [`src/pipelines/nga.py`](../../src/pipelines/nga.py) (`run_gnn`) and
[`src/pipelines/himalaya.py`](../../src/pipelines/himalaya.py) (`gnn_methods`).

## Documentation

1. [Graph formulation & screening](graph_formulation.md): nodes, (Rjb, Repi) edges, v1 → v2 changes
2. [Model architecture](model_architecture.md): `NNConv`, edge MLPs, skip connection, heads
3. [Loss functions](loss_functions.md): data loss, physics adapter, anchors, training loops
4. [Transfer learning](transfer_learning.md): Himalaya (India_ResP) recipe and evaluation
5. [Work log](work_log.md): chronological milestones
6. [PINN calibration (v1, superseded)](pinn_calibration.md) · [Attenuation curves (v1 history)](attenuation_curves.md)

## Notebooks

[`gnn_nga.ipynb`](../../gnn_nga.ipynb) (NGA-West2) and [`gnn_him.ipynb`](../../gnn_him.ipynb) (Himalaya)
load the saved v2 artifacts (`RETRAIN = False`) and regenerate the figures in `results/plots/v2/`.
