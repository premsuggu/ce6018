# GNN loss functions (v2)

Code: [`src/gnn/loss.py`](../../src/gnn/loss.py), [`src/gnn/trainer.py`](../../src/gnn/trainer.py).

The GNN is trained on

```
L = DualMSE(psa, pga)  +  λ_phys · Physics(model)  [+ Σ w · Anchor(model)   (transfer only)]
```

## 1. `DualMSELoss`: data fit

```python
loss = alpha_psa * MSE(psa_pred, psa_true_std) + alpha_pga * MSE(pga_pred, pga_true_std)
```
Targets are standardised per output with the training statistics (`y_mean`, `y_std`,
`y_pga_mean`, `y_pga_std`), so every period contributes on the same scale.

## 2. `PhysicsPINNLoss`: GMM physics (shared with TabNet)

`PhysicsPINNLoss` is a thin adapter around the shared `GMMPhysicsLoss`
([`src/common/physics.py`](../../src/common/physics.py)); the rules (P1–P7) and their
seismological basis are documented once in
[docs/comparison/physics_constraints.md](../comparison/physics_constraints.md).

```python
phys = PhysicsPINNLoss(ns['y_mean'], ns['y_std'], ns['e_mean'],
                       ns['y_pga_mean'], ns['y_pga_std'], periods=PSA_COLS)
penalty = phys(model)            # scalar tensor
phys.last_logs                   # {'P1_distance_decay': ..., ..., 'total_phys': ...}
```

**How the GNN is probed** (`gnn_scenario_fn`): each synthetic scenario
(Rjb, Vs30, Mw, mechanism) becomes one node with a self-loop whose edge attribute is the
training-mean edge vector. With `mean` aggregation this is identical to a node surrounded by
identical neighbours, i.e. the model's response in a representative network context.
Outputs are de-standardised with the PSA **and** PGA statistics, then concatenated as
`[ln PGA, ln PSA(T1..T90)]`.

### Changes from v1

| v1 | v2 |
|---|---|
| Fault ordering RS ≥ SS ≥ NM with margin 0.10–0.20 and a 5–20× weight | removed: empirical, not physics (and it ran on mis-encoded flags) |
| Margins 0.01–0.03 forced curves apart | zero-margin hinges |
| "Curvature" on an uneven distance grid (5, 15, 30, 60, … km) penalised a pure power law | second differences on an even ln R grid (1–300 km) |
| Site ordering everywhere, squared hinge | only where site response is linear (weak shaking, or T ≥ 1 s) |
| No magnitude saturation, magnitude-dependent distance scaling or PGA ≈ PSA(0.01 s) | P4, P5, P7 added |
| `finetune_pinn` de-normalised PGA probes with PSA(0.01 s) statistics | correct PGA statistics passed |

## 3. `AnchorLoss`: L2-SP for transfer learning

```python
anchor = AnchorLoss(source_model, modules=['conv1', 'conv2', 'edge_nn1', 'edge_nn2'])
penalty = anchor(model)          # mean squared distance from the source weights
```
Used in `train_gnn_transfer` to keep the backbone (weight 1.0) and heads (weight 0.1) close to
the NGA-West2 solution while adapting to the small Himalayan catalogue.

## 4. Training loops

| Function | Use |
|---|---|
| `train_gnn(model, train_loader, val_loader, ns, physics_fn=None, lambda_phys=0, anchors=None, params=None)` | generic loop: Adam, ReduceLROnPlateau, grad clipping (5.0), early stopping on `val_data + λ·physics` |
| `finetune_pinn(model, train_loader, ns, alpha, val_loader=None)` | stage 2 on a copy of the model (backward-compatible wrapper) |
| `train_gnn_transfer(source, train_loader, val_loader, ns_source, physics_fn, ...)` | stage A heads only, stage B all weights (backbone LR 5e-5, heads 2e-4), both anchored |

λ is selected on validation data, see [protocol.md](../comparison/protocol.md).
