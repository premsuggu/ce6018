# TabNet physics regularisation (v2)

Code: [`src/tabnet/loss.py`](../../src/tabnet/loss.py) (adapter) and
[`src/common/physics.py`](../../src/common/physics.py) (rules, shared with the GNN).
The rules and their seismological basis: [docs/comparison/physics_constraints.md](../comparison/physics_constraints.md).

## 1. Usage

```python
from src.tabnet import TabNetPhysicsLoss, train_tabnet_staged
stats = bundle.get_scaler_stats()
phys = TabNetPhysicsLoss(stats['x_mean'], stats['x_std'], stats['y_mean'], stats['y_std'], periods=PSA_COLS)
penalty, logs = phys(model.network)      # logs: {'P1_distance_decay': ..., 'total_phys': ...}
model, hist = train_tabnet_staged(model, bundle, phys, stage1_epochs=250, stage2_epochs=80,
                                  stage1_lr=lr, stage2_lr=lr / 10, lambda_phys=lam)
```

## 2. How TabNet is probed

`tabnet_scenario_fn` turns raw scenarios into the 8-D log10 feature row, standardises them
with the training scaler, runs `model.network` **in eval mode** and converts the log10
output to ln (× ln 10).

Eval mode matters. TabNet uses Ghost BatchNorm: in train mode, a probe batch would be
normalised by its own (synthetic) statistics, so the probe curve would not be the curve
the deployed model produces. Gradients still flow in eval mode; only the BN statistics are
frozen. The training mode is restored afterwards.

## 3. What changed from v1 (and why)

| v1 (`TabNetPhysicsLoss`, Oct 2026) | v2 |
|---|---|
| `loss_mag` added `relu(diff_psa)` (the **distance** difference) instead of `diff_m_psa`, so PSA magnitude scaling was never constrained and distance decay was counted twice | P3 uses the magnitude difference for all 91 outputs |
| No magnitude probe used a pure normal fault (only SS, RS, mixture); NM magnitude ordering held in only 24 % of cases | every grid includes SS, RS and NM |
| `loss_curv` was a zero-margin copy of distance monotonicity (and had weight 0 in the notebook) | true second derivative in ln R (P2) |
| Fault ordering RS ≥ SS ≥ NM with margin 0.02 | removed (empirical, not physics) |
| Site ordering at all scenarios with margin | only where site response is linear (P6), zero margin |
| Margins 0.002–0.03 on every term | zero margins everywhere |
| Smoothness via index second differences on the record batch (λ_smooth = 0.02) | optional ln T-correct smoothness, off by default |

## 4. Training recipe

1. Stage 1: data MSE only, Optuna-tuned hyper-parameters (`results/tuning/tabnet_nga_best.json`).
2. Stage 2: data + λ·physics at LR/10 from the stage-1 weights, for each λ in
   {0.3, 1, 3, 10, 30, 100}; keep the lowest validation ln-RMSE whose every rule passes ≥ 98 %
   of the dense audit (`src/pipelines/nga.py::choose_lambda`).

`train_tabnet_staged` restores the best validation-composite state of each stage.
