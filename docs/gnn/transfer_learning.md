# GNN transfer learning to the Himalaya (v2)

Code: [`src/gnn/trainer.py::train_gnn_transfer`](../../src/gnn/trainer.py),
[`src/pipelines/himalaya.py`](../../src/pipelines/himalaya.py), notebook [`gnn_him.ipynb`](../../gnn_him.ipynb).
Results: [docs/comparison/README.md](../comparison/README.md).

## 1. Target data

`dataset/India_ResP.csv`, cleaned by `src/common/data.py::clean_india`: 587 records, 113 events,
the same 90 periods + PGA as the NGA model (no head surgery needed). Station coordinates are
not available, so graphs use (Rjb, Repi) neighbours, which is why the NGA source graphs are
built the same way ([graph_formulation.md](graph_formulation.md)). 33 events have a single
station; they become edgeless graphs instead of being discarded.

## 2. Recipe

```python
from src.gnn import train_gnn_transfer, PhysicsPINNLoss
phys = PhysicsPINNLoss(ns_src['y_mean'], ns_src['y_std'], ns_src['e_mean'],
                       ns_src['y_pga_mean'], ns_src['y_pga_std'], PSA_COLS)
model = train_gnn_transfer(source_model, train_loader, val_loader, ns_src, phys,
                           lambda_phys=lam_from_nga, head_epochs=200, full_epochs=150)
```

| Stage | Trainable | LR | Regularisation |
|---|---|---|---|
| A | `readout_psa`, `readout_pga` | 1e-3 | physics (λ from the NGA model) + head anchor (0.1) |
| B | everything | backbone 5e-5, heads 2e-4 | physics + backbone anchor (1.0) + head anchor (0.1) |

* **Source normalisation is kept** (inputs, edges and targets), so before training the model
  is exactly the zero-shot NGA model.
* **L2-SP anchors** (`AnchorLoss`) keep weights near the NGA solution: 470-odd records cannot
  re-learn spreading, saturation and site scaling on their own.
* **Physics stays on**: the regional model must obey the same P1–P7 as the source.
* Early stopping on validation events (15 % of the fold's training events).

## 3. Evaluation

5-fold event-grouped CV (`results/splits/india_folds.json`), same folds as TabNet. Baselines:
zero-shot, zero-shot + per-period regional offset, and a GNN trained from scratch on India.
Scores use pooled out-of-fold predictions (`results/comparison/himalaya/gnn_cv_summary.csv`).
The deployable model `results/models/v2/gnn_him.pt` is trained on all events (85/15 event split
for early stopping).

## 4. Changes from v1

| v1 (`gnn_him.ipynb`, Oct 2026) | v2 |
|---|---|
| Source trained with shifted fault codes; India flags correct, so the flag meanings differed | consistent encoding |
| NGA edges = haversine km, India edges = \|ΔRepi\| (different meaning, same input slot) | identical edge definition |
| Events with < 4 stations dropped; one 9-event / 68-record test split | all events; 5-fold CV over 113 events |
| Fault-ordering penalty with margin 0.20 and weight 20; checkpoint selection required 90/90 fault ordering | GMM physics only |
| Himalayan target statistics with the NGA heads (initial outputs mis-scaled) | source statistics throughout |
| Zero-variance features divided by 1e-8 (fault_NM in folds without normal events) | unit std for constant columns |
