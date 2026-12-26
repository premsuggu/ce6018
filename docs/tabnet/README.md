# TabNet ground motion model

TabNet (Arik & Pfister, 2021) is an attentive tabular network: sequential decision steps
select features with sparse masks. Here it maps 8 source/site inputs to 91 outputs
(log10 PGA + log10 PSA at 90 periods, 0.01–4 s; reported in ln by the shared evaluation).

Since v2 (Dec 2026) TabNet shares its data, split, physics rules, metrics and training
protocol with the GNN. Start with [docs/comparison/](../comparison/README.md) for results and
the protocol.

## Inputs and outputs

x = [Rjb, log10 Rjb, Vs30, log10 Vs30, Mw, fault_SS, fault_RS, fault_NM]
(NGA codes 0 → SS, {1, 4} → NM, {2, 3} → RS; shared with the GNN via `src/common/features.py`).

y = [log10 PGA, log10 PSA(T1), …, log10 PSA(T90)].

## Source code (`src/tabnet/`)

| Module | Purpose | Key symbols |
|---|---|---|
| [`dataset.py`](../../src/tabnet/dataset.py) | log10 columns on the shared cleaners, bundles from a shared split, optional external (source) scalers | `clean_nga_tabular`, `clean_india_tabular`, `bundle_from_split`, `TabNetDataBundle` |
| [`model.py`](../../src/tabnet/model.py) | build / save / load (`virtual_batch_size` kept in the metadata JSON), inference | `build_tabnet_regressor`, `save_tabnet_bundle`, `load_tabnet_bundle`, `predict_tabnet` |
| [`loss.py`](../../src/tabnet/loss.py) | log-MSE, ln T-correct smoothness, physics adapter onto the shared rules | `TabNetPhysicsLoss`, `tabnet_scenario_fn`, `SpectralSmoothnessLoss` |
| [`trainer.py`](../../src/tabnet/trainer.py) | one generic stage runner; staged training; regional transfer with L2-SP | `train_tabnet_staged`, `train_tabnet_with_physics`, `train_tabnet_transfer`, `ParamAnchor` |
| [`metrics.py`](../../src/tabnet/metrics.py) | legacy log10 metric helpers (comparisons use `src/evaluation`) | `evaluate_tabnet_predictions`, `per_period_tabnet_metrics` |

Pipelines: [`src/pipelines/nga.py`](../../src/pipelines/nga.py) (`run_tabnet`, `tune_tabnet`) and
[`src/pipelines/himalaya.py`](../../src/pipelines/himalaya.py) (`tabnet_methods`).

## Documentation

1. [Model architecture](model_architecture.md): decision steps, attentive / feature transformers
2. [Physics loss](physics_loss.md): adapter, eval-mode probing, v1 → v2 bug fixes
3. [Transfer learning](transfer_learning.md): Himalaya recipe
4. [Work log](work_log.md)

## Quick start

```python
from src.pipelines import nga as P
from src.pipelines.artifacts import load_tabnet_predictor
df, split = P.load_data()                       # shared cleaned data + event split
pred = load_tabnet_predictor('results/models/v2/tabnet_nga.zip')
ln_y = pred.predict_frame(P.part(df, split, 'test'))   # [N, 91] ln units
```

Notebooks: [`tabnet_nga.ipynb`](../../tabnet_nga.ipynb), [`tabnet_him.ipynb`](../../tabnet_him.ipynb).
