# Comparison protocol: TabNet vs GNN

Everything that could make two scores incomparable is fixed in shared code, so the only
difference between the models is the model itself.

| Aspect | Shared choice | Code |
|---|---|---|
| Records | one cleaner per dataset; both models see identical rows | [`src/common/data.py`](../../src/common/data.py) |
| Inputs (8) | Rjb, log Rjb, Vs30, log Vs30, Mw, fault_SS, fault_RS, fault_NM (TabNet log10, GNN ln; equivalent after standardisation) | [`src/common/features.py`](../../src/common/features.py) |
| Fault flags | NGA codes 0 = SS, {1, 4} = NM, {2, 3} = RS; India strings mapped to the same flags | `encode_nga_mechanism`, `encode_india_mechanism` |
| Outputs (91) | PGA + PSA at 90 periods, 0.01–4 s (the NGA ∩ India_ResP intersection) | `PSA_COLS` |
| NGA split | 70/15/15 by EQID, seed 42, saved to `results/splits/nga_split.json` (282 / 60 / 61 events) | [`src/common/splits.py`](../../src/common/splits.py) |
| India evaluation | 5-fold CV grouped by event, record-balanced, `results/splits/india_folds.json`; 15 % of each fold's training events used for early stopping | `make_event_folds`, `fold_partition` |
| Physics | identical rules and probe grids (P1–P7) | [physics_constraints.md](physics_constraints.md) |
| Tuning | Optuna TPE, 20 trials each, objective = stage-1 validation data loss | [`src/pipelines/nga.py`](../../src/pipelines/nga.py) |
| Training recipe | stage 1 data loss → stage 2 data + λ·physics (randomised probes) at LR/10, ≤ 150 epochs, patience 30; λ ∈ {0.3, 1, 3, 10, 30, 100, 300}; choose lowest val ln-RMSE whose every rule passes ≥ 98 % | `choose_lambda` |
| Metrics | ln units, residual = observed − predicted; RMSE also in log10; R² per period *and* pooled; mixed-effects τ/φ/σ | [`src/evaluation/`](../../src/evaluation/) |

## Why the GNN now uses all events

Previously the GNN dropped events with fewer than 4 stations (269 of 403 events), so its test
set could never equal TabNet's. Single-station events are now edgeless graphs. `NNConv`
then reduces to its root (node-wise) transform, so the GNN degrades gracefully to a
feed-forward model where no spatial context exists.

## Why graphs use (Rjb, Repi) neighbours

India_ResP has no station coordinates, so its graphs can only link stations by source
distance. NGA graphs are now built the same way: k nearest stations in (Rjb, Repi) space,
edge attributes [|ΔRjb|, |ΔVs30|, |ΔRepi|]. A source model trained on haversine edges would
otherwise see edge features with a different meaning after transfer. The cost is that the
NGA GNN no longer uses true geographic neighbourhoods.

## Himalayan methods (per model family)

| Method | What it is |
|---|---|
| zeroshot | NGA model applied unchanged |
| offset | zeroshot + per-output mean residual of the fold's training events (a constant regional bias correction) |
| scratch | the same architecture and hyper-parameters trained on Indian data only (with physics) |
| transfer | NGA weights and normalisation; stage A trains output heads only, stage B all weights at a small LR with an L2-SP anchor to the source weights; physics on throughout |

Scores are computed on **pooled out-of-fold predictions**: every Indian record is predicted
once, by a model that never saw its event. The standard deviation across folds is reported
alongside.

## Reproducing

```bash
python -m src.pipelines.nga --model all --trials 20     # NGA tuning + training + test scores
python -m src.pipelines.himalaya --model all             # India CV + final regional models
python -m pytest tests                                   # includes physics audit of saved models
```

Artifacts:
- `results/models/v2/`: checkpoints `tabnet_nga.zip`, `gnn_nga.pt`, `tabnet_him.zip`, `gnn_him.pt`
- `results/comparison/{nga,himalaya}/`: summaries, per-output metrics, physics audits, predictions
- `results/tuning/`: Optuna trials and best parameters
