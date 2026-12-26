# TabNet vs SeismicGNN: v2 results (Dec 2026)

This folder documents the v2 rework: both model families trained and scored under **one**
protocol, with physics constraints limited to genuine GMM behaviour.

| Document | Content |
|---|---|
| [protocol.md](protocol.md) | what is shared (data, split, folds, tuning, training recipe, metrics) |
| [physics_constraints.md](physics_constraints.md) | rules P1–P7, their seismological basis, randomised collocation, audit |
| [work_log.md](work_log.md) | chronological log, issues met, how to resume |

Notebooks: [`tabnet_nga.ipynb`](../../tabnet_nga.ipynb), [`gnn_nga.ipynb`](../../gnn_nga.ipynb),
[`tabnet_him.ipynb`](../../tabnet_him.ipynb), [`gnn_him.ipynb`](../../gnn_him.ipynb),
[`compare_models.ipynb`](../../compare_models.ipynb). Figures: `results/plots/v2/`.
Numbers: `results/comparison/{nga,himalaya}/`.

All errors are in **natural-log units** (divide by 2.303 for log₁₀); residual = observed − predicted.

---

## 1. NGA-West2: 61 unseen test events, identical 2,200 records for both models

| Metric | TabNet | **SeismicGNN** |
|---|---|---|
| PSA RMSE (ln) / (log₁₀) | 0.957 / 0.416 | **0.914 / 0.397** |
| PSA R², per period / pooled | 0.851 / 0.876 | **0.864 / 0.887** |
| PGA RMSE (ln) / R² | 0.982 / 0.844 | **0.919 / 0.863** |
| PSA bias (ln) | +0.115 | +0.147 |
| Mean τ / φ / σ over periods (ln) | 0.748 / 0.768 / 1.078 | **0.591 / 0.749 / 0.957** |
| Physics: worst rule pass rate | 96.2 % (P4) | **99.1 %** |
| Chosen λ_phys | 100 | 10 |
| Parameters | 142,528 | 640,155 |

**Is the difference real?** A paired bootstrap over test events (`src/evaluation/metrics.py::paired_bootstrap`)
gives RMSE(TabNet) − RMSE(GNN):
- PSA: +0.044 ln, 95 % CI [−0.008, +0.113]; P(TabNet better) = 5 %.
- PGA: +0.063 ln, 95 % CI [−0.003, +0.153]; P(TabNet better) = 3.5 %.

So the GNN is better on NGA-West2, by a small margin that is borderline significant at 61 test events.

**Shared caveat:** both models under-predict this test set at short periods (bias ≈ +0.2 ln at PGA to
0.2 s). The τ components show it is an event-level offset: the 61 test events are on average stronger
than the model's median. Neither model has inputs (depth, stress drop, region) that could explain it.

Figures: `results/plots/v2/comparison/01–06_*.png`, per model `results/plots/v2/{tabnet,gnn}_nga/`.

## 2. Himalaya (India_ResP): 5-fold event-grouped CV, pooled out-of-fold (587 records, 113 events)

| Method | PSA RMSE (ln) | PSA R² per period (± fold sd) | PSA R² pooled | PGA R² | PSA bias |
|---|---|---|---|---|---|
| TabNet zero-shot | 1.580 | −0.26 (± 0.44) | 0.41 | −0.79 | +0.82 |
| TabNet + offset | 1.326 | 0.16 (± 0.27) | 0.58 | −0.12 | 0.00 |
| TabNet scratch | 1.371 | 0.25 (± 0.10) | 0.55 | 0.27 | +0.15 |
| TabNet transfer | 1.093 | 0.47 (± 0.14) | 0.72 | −0.32 | +0.07 |
| GNN zero-shot | 2.459 | −2.20 (± 1.24) | −0.44 | −4.89 | +1.57 |
| GNN + offset | 1.859 | −0.79 (± 0.65) | 0.18 | −2.27 | 0.00 |
| GNN scratch | 1.107 | 0.49 (± 0.17) | 0.71 | 0.46 | +0.08 |
| **GNN transfer** | **1.055** | **0.52 (± 0.25)** | **0.74** | **0.47** | +0.06 |

For reference, v1's Himalayan GNN scored a per-period R² of 0.10 and a PGA R² of about 0, on a single
9-event / 68-record holdout.

- **Transfer is the best method for both families.** Applied unchanged, the NGA models are strongly biased
  for the Himalaya: they under-predict by a factor of 2.3 (TabNet) and 4.8 (GNN). An offset alone does
  not fix the magnitude and distance scaling.
- **TabNet vs GNN transfer:** the PSA difference is not significant (+0.038 ln, 95 % CI [−0.078, +0.120]).
  **For PGA the GNN is clearly better** (+0.52 ln, CI [+0.38, +0.67]).
- **Why TabNet's PGA fails:** a few small, distant, hard-rock records (M 4.0–4.7, Rjb 160–480 km,
  Vs30 = 1500 m/s) where TabNet predicts PGA ≈ e⁻¹⁰ g, i.e. 50–900× too low. This is a region with
  almost no NGA-West2 data, and TabNet extrapolates its far-field decay too steeply. From PSA(0.02 s)
  upward the effect is much smaller.
- The GNN trained from scratch is close to GNN transfer, so with 113 events the NGA knowledge helps the
  GNN modestly. For TabNet, transfer is essential (scratch R² 0.25 vs transfer 0.47).
- **Uncertainty:** per-fold R² varies by ±0.14–0.25 between folds. The Himalayan results are limited by
  the data (class-based Vs30, 94 % thrust, 33 single-station events).

Final regional models (trained on all events): `results/models/v2/{tabnet_him.zip, gnn_him.pt}`.

**Figures**
- Per-model Himalaya plots (`results/plots/v2/{tabnet,gnn}_him/`) show **only the Himalayan model**,
  drawn over the India_ResP records with one panel per site class (C 523, B 1068, A 1500 m/s) and an
  M 4–5 data bin.
- How regional adaptation changed each model (Himalaya solid, NGA-West2 dashed, same Vs30 and mechanism
  mix): `results/plots/v2/comparison/11_tabnet_nga_vs_him_attenuation.png`, `12_tabnet_nga_vs_him_spectra.png`,
  `13_gnn_nga_vs_him_attenuation.png`, `14_gnn_nga_vs_him_spectra.png`. The NGA models decay much faster
  beyond about 50 km than the Indian data. Transfer flattens far-field decay and lowers near-source
  amplitudes, most strongly for small magnitudes.
- Known local weakness (GNN Himalaya, site class C, PGA): the M 4.5 and M 5.5 curves approach to within
  0.02 ln near 110 km. They never cross, but the narrowing gap is the residual P5 shortfall (98.4 % pass).
Physics, worst rule: GNN 98.4 %, TabNet 95.1 % (both on P5).

## 3. Physics compliance (dense audit grid, all 91 outputs, all mechanisms)

| Rule | TabNet NGA | GNN NGA | TabNet Him | GNN Him |
|---|---|---|---|---|
| Worst rule pass rate | 96.2 % (P4) | 99.1 % | 95.1 % (P5) | 98.4 % |

- **The GNN passes every rule at ≥ 98 %** in both regions, with worst violations below 0.03 ln.
- **TabNet does not reach 98 %** under any tested λ (0.3–300), even with randomised collocation. That
  lifted it from 88–93 % to 95–97 % and cut its worst violations from 0.44 to about 0.1 ln. Its sparse
  attention masks make it piecewise in the inputs, which shows as small kinks in its attenuation curves
  (`results/plots/v2/tabnet_nga/05_attenuation.png`). Larger λ only traded accuracy for no further gain.

## 4. Overall

| | Winner | Strength of evidence |
|---|---|---|
| NGA-West2 accuracy | GNN | small margin, ~95 % bootstrap confidence |
| Himalaya PSA | tie | not significant |
| Himalaya PGA | GNN | large, significant |
| Physics consistency | GNN | ≥ 98 % vs 95–96 % on the worst rule |
| Size / speed | TabNet | 4.5× fewer parameters |

**Recommendation:** use the GNN (`gnn_nga.pt`, `gnn_him.pt`) as the primary model. Keep TabNet as a
compact baseline. If TabNet is to be used regionally, check it against PGA at small magnitudes and large
distances first.

## 5. Changes from v1 that matter for interpreting the numbers

- v1 scores came from different splits and metric definitions, so they are not comparable with this table.
- The v1 GNN's σ split (τ 0.90 / φ 0.18) was an artefact. The mixed-effects estimate on the corrected
  model gives τ ≈ 0.6, φ ≈ 0.75, in line with published GMMs (φ > τ).
- Fault-mechanism ordering is no longer imposed. At M 6.5, 20 km, Vs30 450 m/s both models learn
  reverse > strike-slip at about 78 % of the 91 outputs. They disagree on normal faults: the GNN puts them
  below strike-slip at every output, TabNet above at every output. Normal faults are only 986 of 15,477 NGA
  records (6 %), so this effect is weakly determined by the data. That uncertainty is the reason it is not
  constrained.
- Training time is not compared: the runs shared the machine with other jobs and were interrupted, so
  wall-clock times (TabNet 38 min, GNN 2.9 h for the final λ search) mostly reflect load, not cost.
