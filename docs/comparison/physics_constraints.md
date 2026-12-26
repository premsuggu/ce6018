# GMM physics constraints (shared by TabNet and the GNN)

Code: [`src/common/physics.py`](../../src/common/physics.py) (rules, probe grids, training penalty)
and [`src/evaluation/physics_check.py`](../../src/evaluation/physics_check.py) (audit).

Both model families are regularised by **one** implementation. Each model supplies only a
*scenario predictor*, a function `(Rjb, Vs30, Mw, fault) -> ln Y[PGA, PSA(T1..T90)]`:

| Model | Adapter | How a scenario is evaluated |
|---|---|---|
| TabNet | `tabnet_scenario_fn` ([`src/tabnet/loss.py`](../../src/tabnet/loss.py)) | 8-D log10 feature row, network in eval mode (Ghost BN running stats), output × ln 10 |
| GNN | `gnn_scenario_fn` ([`src/gnn/loss.py`](../../src/gnn/loss.py)) | one node with a self-loop carrying the training-mean edge attributes (= a node with identical neighbours) |

## 1. Design principles

1. **Only physics is penalised.** Each rule follows from the functional form shared by
   modern GMMs (e.g. the NGA-West2 models BSSA14, ASK14, CB14, CY14):

   ln Y = F_E(M) + [c1 + c2 (M − Mref)] · ln √(Rjb² + h²) + c3 · Rjb + F_site(Vs30, PGA_rock) + …

2. **Zero margins.** Every rule is a hinge `relu(violation)` with no margin. The previous
   implementations used margins of 0.01–0.20 ln units, which *forced* artificial gaps
   between curves (e.g. reverse ≥ strike-slip + 0.10), not physics.
3. **Correct derivatives.** Distance probes are evenly spaced in ln R, so finite differences
   are true log-log derivatives. (The old GNN curvature term used an uneven grid and
   penalised even a perfectly straight power-law decay.)
4. **Randomised collocation during training.** Every training step draws fresh probe positions:
   the ln R and ln Vs30 ladders are shifted by a random fraction of their step (even spacing is
   kept, so second differences stay exact), and magnitude levels and ladder positions are
   jittered (`build_probe_grids(rng=...)`). The rules are therefore enforced across the whole
   domain, not only at fixed points. This matters for TabNet: its sparse attention masks make
   it piecewise in its inputs, so with a fixed grid it satisfied the probes while kinking
   between them (dense-audit pass rates of 88–93 % for P2, P4 and P5, worst violations
   0.44 ln). Validation uses the fixed grid, so the early-stopping monitor is deterministic.
5. **Train/audit separation.** Training uses a coarse probe grid; the reported audit uses a
   denser grid (40 distances, 7 magnitudes, 6 Vs30 values, finer M steps), so passing the
   audit is not just memorising the probes.

## 2. The rules

| Rule | Condition (ln units) | Physical basis | Probe domain |
|---|---|---|---|
| **P1** distance decay | ∂lnY/∂lnR ≤ 0 | geometric spreading + anelastic attenuation | R 1–300 km, M 4.5–7.5, Vs30 270–1100 (200–1000 in audit), SS/RS/NM |
| **P2** distance curvature | ∂²lnY/∂(lnR)² ≤ 0 | finite-fault saturation makes the near-source slope → 0, anelastic term c3·R steepens decay at distance ⇒ **concave** in log-log (no upward "hooks") | same |
| **P3** magnitude scaling | ∂lnY/∂M ≥ 0 | larger ruptures radiate more energy | distance grid + saturation grid |
| **P4** magnitude saturation | ∂²lnY/∂M² ≤ 0 **for M ≥ 6** | above the hinge magnitude scaling flattens (finite-fault / corner-frequency saturation). Below the hinge the NGA-West2 models are linear or mildly convex at long periods, so no constraint is applied there | M 6.0–7.8, R 1–150 km |
| **P5** magnitude-dependent distance scaling | lnY(M₂) − lnY(M₁) non-decreasing with R (M₂ > M₁) | c2 > 0 in all NGA-West2 models: large events attenuate more slowly, so magnitude curves fan out with distance and converge near the source | distance grid |
| **P6** linear site amplification | ∂lnY/∂lnVs30 ≤ 0 **where the site response is linear**: weak shaking (M ≤ 5.5 at R ≥ 5–20 km, M 6.5 at R ≥ 60 km, M 7.5 at R ≥ 100 km) at all periods, and T ≥ 1 s for all scenarios | softer sites amplify. Under strong short-period shaking, soft soils respond nonlinearly and can *de-amplify*, so a strict ordering there would be unphysical | Vs30 180–1500 m/s |
| **P7** short-period limit | \|lnPSA(0.01 s) − lnPGA\| ≤ 0.05 | a 0.01 s oscillator is effectively rigid, so PSA → PGA (the data's median ratio is 1.005) | distance grid |
| (optional) spectral smoothness | mean (∂²lnPSA/∂(lnT)²)² | median spectra are smooth in period (GMM coefficients are smoothed across T). A weak regulariser, **off by default** (`w_smooth = 0`) | distance grid |

**Not constrained: fault-mechanism ordering.** Whether reverse > strike-slip > normal is an
empirical, period-dependent effect on which the NGA-West2 models disagree (BSSA14 has
strike-slip ≈ reverse at PGA). It is left to the data. (The removed penalty also ran on a GNN
mechanism encoding that was shifted by one code; see the work log.)

## 3. Training penalty

```python
# src/common/physics.py (simplified)
total = sum(w_k * relu(violation_k).mean() for k in rules)      # w_k = 1 by default
loss  = data_mse + lambda_phys * total
```

`lambda_phys` is chosen per model on the validation set (§3 of [protocol.md](protocol.md)):
the smallest validation error among candidates whose every rule passes ≥ 98 % of the audit.

## 4. Audit

```python
from src.evaluation import physics_compliance
audit = physics_compliance(predictor.scenario, period_seconds(PSA_COLS))
#    rule  pass_rate  n_checked  max_violation
```

A finite difference passes when its violation is ≤ 10⁻³ ln units (P7: ≤ its 0.05 tolerance).
`tests/common/test_physics.py` checks that a hand-built BSSA14-style GMM passes every rule
with zero penalty and that each deliberately broken variant is caught by the matching rule.
