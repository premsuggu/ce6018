# TabNet transfer learning to the Himalaya (v2)

Code: [`src/tabnet/trainer.py::train_tabnet_transfer`](../../src/tabnet/trainer.py),
[`src/pipelines/himalaya.py`](../../src/pipelines/himalaya.py), notebook [`tabnet_him.ipynb`](../../tabnet_him.ipynb).
Results: [docs/comparison/README.md](../comparison/README.md).

## Recipe

```python
from src.tabnet import bundle_from_split, train_tabnet_transfer, TabNetPhysicsLoss
bundle = bundle_from_split(india_df, split, PSA_COLS, scaler_X=nga_scaler_X, scaler_y=nga_scaler_y)
phys = TabNetPhysicsLoss(nga_scaler_X.mean_, nga_scaler_X.scale_, nga_scaler_y.mean_, nga_scaler_y.scale_, PSA_COLS)
model, hist = train_tabnet_transfer(nga_model, bundle, phys, lambda_phys=lam_from_nga,
                                    head_epochs=200, full_epochs=150, head_lr=3e-3, full_lr=3e-4, batch_size=64)
```

| Stage | Trainable | LR | Regularisation |
|---|---|---|---|
| A | `tabnet.final_mapping` (the output layer) | 3e-3 | physics |
| B | all weights | 3e-4 | physics + L2-SP anchor to the NGA weights (`ParamAnchor`, weight 1.0) |

* Indian records are standardised with the **NGA scalers**, both inputs and targets, so the
  network starts at the NGA (zero-shot) predictions. This is the "scaler mismatch" lesson of
  the 2026 transfer experiments (`docs/legacy_docs/tabnet/`).
* Batch size 64 and Ghost-BN chunks of the tuned size; the physics probes run in eval mode.
* Evaluation, baselines and the final model follow the shared protocol
  ([docs/comparison/protocol.md](../comparison/protocol.md)), with the same folds as the GNN.
