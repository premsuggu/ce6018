# Deep-Learning Ground Motion Models for NGA-West2 and the Himalaya

**CE6018 project report: complete history, methods, results and verification (February to October 2026)**

Repository: `premsuggu/ce6018` · Branch `main` at commit `bfbbe63` · Report date: 31 October 2026

---

## Contents

1. Executive summary
2. Project timeline and contributors
3. Problem statement and seismological background
4. Datasets and data engineering
5. Phase 1: course tutorials (Feb–Mar 2026)
6. Phase 2: first TabNet transfer experiments (Mar–Apr 2026)
7. Phase 3: model zoo, clustering and the universal plotting suite (Apr–May 2026)
8. Phase 4: physics-informed TabNet transfer learning (May–Jul 2026)
9. Phase 5: Graph Neural Network on NGA-West2 (Sep 2026)
10. Phase 6: GNN transfer learning to the Himalaya (Sep–Oct 2026)
11. Phase 7: TabNet rebuilt from scratch on NGA-West2 (Oct 2026)
12. Physics constraints: how they are enforced
13. Independent re-verification of the current models
14. Issues found during verification
15. Limitations and recommended next steps
16. Appendix A: repository map
17. Appendix B: how to reproduce
18. Appendix C: provenance of every number

---

## 1. Executive summary

The project builds machine-learning **ground motion models (GMMs)**. A GMM predicts how strongly the ground shakes at a site during an earthquake. The shaking is described by peak ground acceleration (PGA) and by 5%-damped pseudo-spectral acceleration (PSA) at 90 oscillator periods from 0.01 s to 4 s. The inputs describe the earthquake source (moment magnitude $M_w$, fault mechanism), the wave path (Joyner–Boore distance $R_{jb}$) and the site ($V_{s30}$, the average shear-wave velocity in the top 30 m). The project has two goals:

1. **Global model.** Learn an accurate, physically sensible model from the large NGA-West2 database (21,540 records).
2. **Regional transfer.** Adapt that knowledge to the data-sparse Himalayan region (773 records in `HimData-2.csv`, 588 in `India_ResP.csv`).

The work ran in seven phases over nine months (Section 2). Several model families were tried along the way: ANN, LSTM, BNN, VAE/CVAE, GAN/CGAN, PCA-ANN, TabNet and finally a Graph Neural Network. Three trained models are current and were re-evaluated for this report from their saved checkpoints:

| Model (checkpoint) | Test set | PSA R² (mean per period) | PSA R² (pooled) | PSA RMSE (log₁₀) | PGA R² | PGA RMSE (log₁₀) |
|---|---|---|---|---|---|---|
| **TabNet, NGA-West2** (`seismic_tabnet_nga.zip`) | 61 unseen events, 1,606 records | **0.893** | 0.906 | 0.407 | **0.908** | 0.368 |
| **GNN, NGA-West2** (`seismic_gnn.pt`) | 41 unseen events, 2,838 records | 0.851 | 0.873 | 0.414 | 0.849 | 0.398 |
| **GNN, Himalaya transfer** (`seismic_gnn_him.pt`) | 9 unseen events, 68 records | 0.096 | 0.557 | 0.585 | −0.001 | 0.548 |
| GNN zero-shot on the Himalaya (no adaptation) | same 9 events | −2.89 | −0.809 | 1.181 | −3.95 | 1.218 |

*All splits are by earthquake event, so no event appears in more than one split. The two R² definitions are explained in Section 13.1.*

**Main conclusions**

- On NGA-West2, **TabNet and the GNN reach similar accuracy**: a PSA error of about 0.41 log₁₀ units, or a factor of about 2.6. TabNet is somewhat better on PGA and on per-period R². The two test sets differ. On the only 5 events they share (90 records), neither model is clearly better (Section 13.3).
- **Physics regularisation works where it is applied.** Distance decay is monotonic for more than 96% of probed curves in every model, and the GNNs order magnitudes correctly in almost 100% of cases. TabNet's documented "100% physics pass" holds only for the PGA, strike-slip slice its notebook checks. Over all 91 outputs and all three mechanisms, magnitude ordering holds in 74.7% of cases and mechanism ordering in 72.1%. The failures concentrate in normal-faulting inputs (Section 13.4).
- **Transfer to the Himalaya is the open problem.** The global GNN applied directly is badly biased: it underpredicts the recorded Himalayan motions by a factor of about 6 ($e^{1.8}$). Transfer learning removes that bias, but the regional model still has little skill at any single period. Its per-period R² is about 0.10 and its PGA R² about 0. The test set is also small: 9 events and 68 records. An earlier TabNet transfer on a 27-period target (April 2026) reached R² 0.756, but it had jagged, unphysical attenuation curves.
- **Verification found four defects that the project documents do not mention** (Section 14). The most serious is that the GNN's NGA-West2 fault-mechanism encoding is shifted by one code. As a result, 53% of records (all strike-slip events) carry no mechanism flag, and reverse faults are labelled "normal". This affects the GNN's mechanism results and its physics loss.
- **Software quality.** The active code lives in `src/gnn`, `src/tabnet` and `src/plotting`. It has 39 automated tests, all passing (`pytest tests`, 17 s, run on 31 Oct 2026).

---

## 2. Project timeline and contributors

### 2.1 Timeline (reconstructed from 91 git commits)

| Dates (2026) | Phase | What happened | Key commits |
|---|---|---|---|
| 20 Feb – 10 Mar | **1. Tutorials** | Course tutorials 1–3 (later 4–5): data exploration, linear regression vs ANN for PGA, multi-output PyTorch ANN for 92 outputs | `1935d97`, `b3ed41e` |
| 13 Mar – 2 Apr | **2. First TabNet + BNN** | TabNet and BNN notebooks; NGA-West2 and HimData-2 added; first NGA→Himalaya TabNet transfer run on Kaggle GPUs | `6c28af6`, `9d9c9ae`, `6a28387` |
| 16 – 18 Apr | 2. TabNet transfer v2 | `tabnet_himalaya2.ipynb`: 92-output source model, lossless truncation to 27 shared periods, fine-tuning on HimData-2 | `05c1657` |
| 18 Apr – 3 May | 3. Plotting | Binned-residual, sigma, attenuation and table plots; repeated design passes | `d12125c` … `fa1968c` |
| 9 – 16 May | **3. Model zoo** | Universal plotting suite and unified data loader (NGA / Himalaya / ESM registry); ANN, LSTM, GAN, BNN, PCA-ANN, VAE, CVAE, CGAN; clustering of the ISC-GEM catalogue (k-means, DBSCAN, GMM); FAS-ANN | `1fd80c9`, `aa56d4e` … `46badfe` |
| 19 May | 3. | CGAN rewritten as a WGAN-GP; `India_ResP.csv` added; ESM/FAS/ISC-GEM data removed | `1cd272f` |
| 26 May – 8 Jun | **4. Physics TabNet transfer** | `him_tabnet.ipynb`, PINN plan, Optuna-driven sequential search for the Himalayan model, transfer from the truncated source | `59d8411`, `a9852de`, `ba6ff19` |
| 1 – 11 Jul | 4. | `tabnet_physics_finetune.py`: physics-regularised fine-tuning of source and transfer models; anchor loss removed; critical review of the curves (`others/limitations.md`) | `e5389aa` … `a058d41` |
| 5 Sep | Cleanup | Old code moved to `others/` and `docs/legacy_docs/`; `AGENTS.md`; modular GNN engine created from the reference notebook `others/gnn/GNN.ipynb` | `5f0c399`, `7fb88d6`, `69c559d` |
| 6 – 11 Sep | **5. GNN on NGA-West2** | Attenuation-plot diagnosis, `RETRAIN` flag, ReLU→SiLU upgrade, representative fault mixture, plotting-suite audit | `37aa7a9` … `220cf17` |
| 18 Sep – 6 Oct | **6. GNN Himalaya** | 90-period harmonisation, `gnn_him.ipynb`, vectorised physics loss, anchor loss, normalisation-buffer fixes | `72adcd9`, `325f0df` |
| 6 – 12 Oct | **7. TabNet rebuild** | `src/tabnet/` written from scratch; six-term physics loss; staged training; denser scatter in plots | `1fdf9bb`, `bfbbe63` |

### 2.2 Contributors (from `git shortlog`)

| Author | Commits | Main contributions |
|---|---|---|
| premsuggu | 69 | Project lead; TabNet (all versions), GNN, plotting suite, data loader, documentation |
| Vallabh Mahajan | 6 | Standalone ANN/BNN/CVAE/CGAN notebooks, FAS-ANN, DBSCAN and GMM clustering |
| Ved Nitin Korde (ved2409) | 7 | ISC-GEM catalogue, k-means and clustering scripts |
| aneeshpreddy | 4 | ESM dataset (`ESM_Inputs_8543.mat`), check-ins to the model zoo |
| Raghava Sriman | 2 | Appears to have run the GAN training (`06_GAN_Training.ipynb` contains their local path) |

---

## 3. Problem statement and seismological background

### 3.1 What a ground motion model does

A GMM gives the median and the scatter of a ground-motion measure $Y$ for a scenario $(M_w, R_{jb}, V_{s30}, \text{mechanism})$. Because $Y$ varies over several orders of magnitude, models work in log space:

$$\ln Y = f(M_w, R_{jb}, V_{s30}, \text{FM}) + \delta B_e + \delta W_{es}$$

Here $\delta B_e$ is the **between-event** residual, shared by every station that recorded event $e$, with standard deviation $\tau$. $\delta W_{es}$ is the **within-event** residual, with standard deviation $\phi$. The total standard deviation is $\sigma = \sqrt{\tau^2+\phi^2}$.

### 3.2 Physical behaviour a credible model must have

These rules come from the project's `AGENTS.md` and the physics docs. They are used as constraints throughout:

| Rule | Mathematical form | Physical reason |
|---|---|---|
| Distance decay | $\partial \ln Y / \partial R_{jb} \le 0$ | Geometric spreading and anelastic attenuation |
| No far-field "hooks" | Decay continues at large $R$; no upward bend | Energy cannot increase with distance |
| Near-source saturation | Curves flatten as $R_{jb}\to 0$ | Finite fault size and depth: $R_{\text{eff}} = \sqrt{R_{jb}^2 + h^2}$ |
| Magnitude scaling | $\partial \ln Y / \partial M_w > 0$, concave | Larger ruptures release more energy, with saturation |
| Magnitude ordering | $Y(7.5) > Y(6.5) > Y(5.5)$ at every $R$ | Curves for different magnitudes must not cross |
| Site amplification | $Y(150) > Y(360) > Y(760) > Y(1100\ \text{m/s})$ | Softer soils amplify, at least in the linear range |
| Mechanism | Reverse ≥ strike-slip ≥ normal | Higher stress drops in compressional regimes |
| Spectral smoothness | Small second differences across periods | Response spectra are smooth functions of period |

### 3.3 Why event-level splitting matters

Every station that records the same earthquake shares that event's stress drop, depth and radiation pattern. If one event's records are split between training and test sets, the test score is inflated. In Phases 1–4 the data was split **record by record**, which is affected by this. Phases 5–7 split **by event** (`EQID` / `EvID`, 70/15/15). Scores from the two kinds of split must not be compared directly.

---

## 4. Datasets and data engineering

### 4.1 Datasets

| File | Records × columns | Events / stations | Role |
|---|---|---|---|
| `Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx` (44 MB) | 21,540 × 274 | global, shallow crustal | Source (pre-training) dataset; has station coordinates |
| `HimData-2.csv` | 773 × 36 | 149 / 235 | Himalayan target used in Phases 2–4 (27 shared periods); no coordinates |
| `India_ResP.csv` | 588 × 102 | 113 / 204 | Himalayan/Indian target used in Phase 6; same 90 periods as NGA |
| *Removed (May 2026)*: `ESM_Inputs_8543.mat`, `Dataset-FAS.csv`, `isc-gem-cat.csv` | — | — | Data-loader registry, FAS-ANN and clustering experiments |

### 4.2 Screening of NGA-West2 (`src/gnn/dataset.py`, `src/tabnet/dataset.py`)

1. Read the file with `pd.read_excel(..., engine="calamine")`, which is much faster than openpyxl.
2. Drop rows with `-999` or missing values in $M_w$, $R_{jb}$, $R_{rup}$, $V_{s30}$, PGA or any of the 90 PSA periods.
3. Keep $4.0 \le M_w \le 7.9$ and $0 \le R_{jb} \le 1000$ km. Require all targets to be positive.
4. Clip $R_{jb}$ at 0.01 km before taking logs.
5. One-hot encode the fault mechanism from `Mechanism Based on Rake Angle`. Section 14.1 shows the GNN does this incorrectly.

**Result:** 15,477 clean records from 403 events. The GNN additionally requires station coordinates and at least 4 stations per event, which leaves **269 event graphs and 15,264 station nodes**. Of the clean records, 716 have $R_{jb} < 10$ km, 338 have $R_{jb} < 5$ km and 114 have $R_{jb} < 1$ km.

### 4.3 Feature and target design (current models)

$$\mathbf{x} = [R_{jb},\ \log R_{jb},\ V_{s30},\ \log V_{s30},\ M_w,\ \text{SS},\ \text{RS},\ \text{NM}] \in \mathbb{R}^8$$

$$\mathbf{y} = [\log \text{PGA},\ \log \text{PSA}(T_1), \dots, \log \text{PSA}(T_{90})] \in \mathbb{R}^{91}, \quad T \in [0.01, 4.0]\ \text{s}$$

The GNN uses natural logs ($\ln$). TabNet uses $\log_{10}$. Because $\ln x = 2.3026\,\log_{10} x$, every comparison in this report states its units. The 90 periods are the exact overlap between NGA-West2 and `India_ResP.csv`. Indian instruments were band-pass filtered at about 0.2–0.25 Hz, so the regional catalogue has no reliable data beyond 4 s. Because the period grid matches, a regional model can reuse the source output layer unchanged.

### 4.4 Himalayan catalogue after screening (`clean_india_resp`)

- 587 of 588 records pass screening.
- **Mechanisms:** Thrust 552, strike-slip 23, oblique-thrust 11, normal 1.
- **Site classes:** C 267, A 230, B 90. There is no class D or E, so there is no soft-soil data.
- $V_{s30}$ comes from fixed class proxies: A = 1500, B = 1067.7, C = 523.1, D = 254.6 and E = 150 m/s.
- Event graphs (≥ 4 stations): **52 events, 488 records**. The 70/15/15 split gives 36/7/9 events with 356/64/68 records.

---

## 5. Phase 1: course tutorials (Feb–Mar 2026)

The project started with CE6018 tutorial notebooks. They were later deleted (`b57a4c7`) and were recovered from git history for this report. All of them used a **random 80/20 record split**.

| Tutorial | Content | Recorded result |
|---|---|---|
| 1 | Loading the NGA flatfile, exploratory plots | — |
| 2 | $M_w$, $R_{jb}$, $V_{s30}$ vs PSA; linear regression vs scikit-learn MLP (100-50-25) | PGA: linear R² 0.587 → ANN R² 0.732. PSA(0.01 s): 0.586 → 0.743 |
| 3 | Multi-output PyTorch ANN (2 hidden layers × 15 neurons) predicting PGA, PGV and 90 SA values | Overall R² 0.722 (scaled space); PGA R² 0.714, PGV R² 0.791 |
| 4 | LSTM that unrolls over the period axis, compared with an ANN | No metrics saved |
| 5 | Single-hidden-layer ANN with a search over hidden size (15–35) | Mean R² over 92 outputs **0.906** (log₁₀); RMSE 0.367; lowest output R² 0.874 at T = 0.085 s |

**What was learned.** Moving from linear regression to a neural network gained about 0.15 in R². A single small hidden layer was already competitive. Fast loading with `python-calamine` came from this phase.

---

## 6. Phase 2: first TabNet transfer experiments (Mar–Apr 2026)

**TabNet** (Arik & Pfister, 2021) is a tabular deep network. At each of several decision steps it uses sparse attention (sparsemax) to pick which input features to use, which makes it behave somewhat like a sequence of decision trees. This phase tested whether a TabNet trained on NGA-West2 could be fine-tuned to the Himalaya.

- **Kaggle run** (`kaggle/tabnet-himalaya.ipynb`). The source model reached R² 0.867. The transfer configurations tried scored between R² −0.09 and 0.41; the best result of the sweep was 0.399–0.409.
- **`tabnet_himalaya2.ipynb`** (16–18 Apr; results in `results/tabnet-himalaya2/test_experiment_metrics.json`):
  - The source model (92 outputs, $n_d=32$, 3 steps, learning rate 3e-3, batch 256) reached **R² 0.9006** on NGA.
  - Its output layer was cut down to the **27 periods shared with HimData-2**. This was checked to be lossless: R² was 0.9011 before and after.
  - Fine-tuning on HimData-2 unfroze 70 parameter tensors, with learning rate 3e-3, batch 64 and smoothness weight 0.05. It gave **R² 0.756** (per-output range 0.648–0.830; RMSE 0.371 log₁₀).
  - The documentation records that these models fit well but had **jagged, unphysical attenuation curves**. This motivated the physics work in Phase 4.

---

## 7. Phase 3: model zoo, clustering and the universal plotting suite (Apr–May 2026)

### 7.1 Infrastructure

- **Unified data loader** (`src/data_loader.py`, restored in September). A registry maps `nga`, `him` and `esm` to one schema: features `mag, log10_dist, log10_vs30, mech, depth`; targets `log10_pga, log10_pgv, log10_sa_T`.
- **Universal plotting suite** (`src/plotting/`). One `config.py` selects the checkpoint, model type and dataset. `run_plots.py` then produces exploratory plots, spectra, residuals, attenuation curves, σ decomposition, SHAP explanations and Excel tables for any model type (`tabnet, ann, lstm, gan, bnn, cgan, vae, cvae, pca_ann`).

### 7.2 Model zoo results (`notebooks/0X_*.ipynb`, recovered from git)

All of these used the same **random record-level split**. Their R² is the **mean of per-output R²** in log₁₀ space.

| Model | Architecture (from notebook) | R² | RMSE (log₁₀) | Notes |
|---|---|---|---|---|
| ANN | MLP 512-256-128, dropout 0.1, AdamW | 0.893 | 0.393 | |
| LSTM | Encoder 256-128 → LSTM(128) unrolled over periods | 0.842 | 0.478 | Teacher forcing |
| BNN (MC dropout) | MLP 512-512-256-128, dropout 0.2 | — | — | Saved notebook has no outputs |
| VAE / CVAE | Encoder–decoder, KL weight 1e-5, smoothness penalty | — | — | No outputs saved |
| GAN | G 256-512-512, D 512-256, MSE + adversarial | 0.875 | 0.425 | |
| CGAN | G 1024-768-512-256, D 512-256-128, $\lambda_{MSE}=100$ | 0.905 | 0.371 | Output is labelled "NGA test", but at that commit the config points to `Dataset-03.xlsx`. Later rewritten as a WGAN-GP |
| PCA + ANN | PCA on targets (99.9% variance), MLP on the components | — | — | No outputs saved |

**Takeaway.** With a random split, every model family reached R² of about 0.85–0.90, so architecture mattered less than data handling and physical plausibility. This led the project to concentrate on TabNet with physics constraints, and later on a spatial GNN.

### 7.3 Side studies

- **Clustering of the ISC-GEM earthquake catalogue** (74,158 events), by Ved and Vallabh:
  - k-means: 8 clusters on lat/lon/depth/$M_w$ and 8 on fault geometry; 11 epicentre clusters.
  - DBSCAN: 14 magnitude clusters (1.7% noise).
  - Gaussian mixture: 8 clusters, mostly thrust or strike-slip.
  - These were exploratory and were not used in the GMMs.
- **FAS-ANN** (Vallabh): an ANN predicting Fourier amplitude spectra from `Dataset-FAS.csv`. Removed on 19 May.

---

## 8. Phase 4: physics-informed TabNet transfer learning (May–Jul 2026)

### 8.1 Method (`src/tabnet_physics_finetune.py`, now in `others/` and `docs/legacy_docs/`)

At each training step, the loss builds **synthetic probe scenarios**. It varies one input at a time and penalises predictions that break the physics rules:

$$\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}}\left(w_d \mathcal{L}_{\text{dist}} + w_m \mathcal{L}_{\text{mag}} + w_c \mathcal{L}_{\text{curv}} + w_n \mathcal{L}_{\text{near}}\right) \;[+\ \lambda_{\text{anchor}}\mathcal{L}_{\text{anchor}}]$$

Each penalty is a one-sided hinge on a finite difference. For example, $\mathcal{L}_{\text{dist}} = \text{mean}\,\text{ReLU}(\hat y(R_{i+1}) - \hat y(R_i))$. Optuna tuned the physics weights for the source model and the learning rate, weight decay and $\lambda_{\text{phys}}$ for the transfer model, over about 20 trials.

### 8.2 Results (`results/tabnetv2/*/final_metrics.json`)

| Stage | Before | After physics fine-tuning |
|---|---|---|
| Source model (NGA, 27 periods) | R² 0.8996, RMSE 0.383 | R² **0.8175**, RMSE 0.520 |
| Transfer model (HimData-2) | R² −0.8425 (zero-shot) | R² **0.3723**, RMSE 0.560 |

### 8.3 Lessons recorded at the time

- **Physics constraints cost accuracy.** Source R² fell by 0.08. The physics loss bought smoother curves but made the data fit worse.
- **Anchor loss was removed.** It pulled the transfer model's outputs toward the source model's. Because the source model is badly biased on Himalayan inputs (R² −0.84), anchoring pulled the transfer model toward that bias, so $\lambda_{\text{anchor}}$ was set to 0.
- **Scaler mismatch bug.** The source and transfer bundles dropped NaN rows differently, which gave different `StandardScaler` statistics and very negative R². It was fixed by building both from the same function.
- **Self-review (`others/limitations.md`, 11 Jul).** The median curves sat below the data cloud, near-field saturation was too low, there were local wiggles, magnitudes were poorly separated near the source, and the plot range should be capped at 300 km.

<figure><img src="results/tabnetv2/transfer_physics_finetune/final_attenuation.png"><figcaption>Figure 1. Phase 4: attenuation curves of the physics-fine-tuned TabNet transfer model (HimData-2), as saved in <code>results/tabnetv2/transfer_physics_finetune/</code>.</figcaption></figure>

---

## 9. Phase 5: Graph Neural Network on NGA-West2 (Sep 2026)

### 9.1 Idea

A tabular model treats every record on its own. A GNN instead treats **each earthquake as a graph**. Each node is a recording station, and edges link nearby stations, so a prediction at one station can use information from its neighbours. The design comes from the reference notebook `others/gnn/GNN.ipynb` and was rebuilt as the package `src/gnn/`.

| Element | Definition |
|---|---|
| Graph | One per event (`EQID`); events with ≥ 4 stations |
| Nodes | Stations, with the 8-dimensional feature vector of Section 4.3 (ln units) |
| Edges | $k=4$ nearest neighbours by Haversine distance on station latitude/longitude; undirected, edge attributes averaged in both directions |
| Edge attributes | $[\,|\Delta R_{jb}|,\ |\Delta V_{s30}|,\ d_{\text{hav}}\,]$ |
| Targets | $\ln\text{PSA} \in \mathbb{R}^{90}$ and $\ln\text{PGA}$ |

$$d_{\text{hav}} = 2R_\oplus \arcsin\sqrt{\sin^2\tfrac{\Delta\varphi}{2} + \cos\varphi_1\cos\varphi_2\sin^2\tfrac{\Delta\lambda}{2}}, \quad R_\oplus = 6371\ \text{km}$$

### 9.2 Architecture (`SeismicGNN`, `src/gnn/model.py`)

The layers below are as printed by the notebook. There are **1,203,419 parameters**. The 64/32 layer sizes quoted in the older `docs/project_report.md` are wrong.

| Block | Shape |
|---|---|
| Input normalisation | Buffers `x_mean`, `x_std`, `e_mean`, `e_std` stored in the checkpoint |
| `conv1` = NNConv(8 → 256, aggregation = mean) | Edge network 3 → 32 → 2048 (an 8×256 weight matrix generated per edge) |
| `conv2` = NNConv(256 → 128) | Edge network 3 → 32 → 32,768 (a 256×128 weight matrix per edge) |
| Skip connection | Concatenate the 128-dim embedding with the 8 normalised inputs (136 dims) |
| PSA head | 136 → 64 → 90 |
| PGA head | 136 → 32 → 1 |
| Activation | SiLU, $x\,\sigma(x)$; earlier versions used ReLU |

Edge-conditioned convolution:

$$\mathbf{h}_i^{(l+1)} = \Theta\,\mathbf{h}_i^{(l)} + \frac{1}{|\mathcal N(i)|}\sum_{j\in\mathcal N(i)} \mathbf{h}_j^{(l)}\, h_\Theta(\mathbf{e}_{ij})$$

**Architecture search** (reference notebook, validation MSE):

- Mean aggregation scored 0.230, max 0.254 and add 0.422.
- Two layers (0.215) beat three (0.249).
- Widths 64→32, 128→64 and 256→128 scored 0.230, 0.227 and 0.225.
- The best learning rate / weight decay setting reached 0.202.

### 9.3 Training (`gnn_nga.ipynb`)

1. **Baseline.** Adam, learning rate 0.01, weight decay 1e-4, batch of 32 graphs, early stopping with patience 35. The loss is `DualMSELoss`: MSE on standardised ln PSA plus MSE on standardised ln PGA. Training stopped at epoch 81 with best validation MSE 0.204.
2. **Physics fine-tuning** (`finetune_pinn`). 60 epochs, learning rate 5e-4, α = 5. Synthetic **3-node ring graphs** (whose edge attributes are set to `e_mean`) are used to penalise violations of site ordering and mechanism ordering. The penalty fell from 1.45 to 0 by epoch 15.

### 9.4 Engineering issues solved in this phase

- **Attenuation curves looked like underprediction.** The plotted curves were evaluated at rock ($V_{s30}=760$), strike-slip, and edge attributes of zero. The data, by contrast, is mostly soil with mixed mechanisms. Evaluating at the median soil $V_{s30}$ gave 0.1597 g against an empirical median of 0.1601 g. The plots were then rewritten to the three-site-class reference layout (`others/attenuation_ref.jpeg`), and later to a mechanism mixture representative of each magnitude bin.
- **Kinks in the curves.** ReLU produced slope breaks at about 60–120 km. Switching to SiLU removed them.
- **`RETRAIN` flag and checkpoint loader.** `load_seismic_gnn` loads the weights and normalisation buffers in one call, and slices output heads trained on more periods down to 90.
- **Plotting-suite audit (10 Sep).** Restored `data_loader.py` and `utils.py`. Corrected the variance split in `tables.py` so that $\tau^2 + \phi^2 = \sigma^2$. Hardened the plotting functions against missing columns.

### 9.5 Results (re-verified; see Section 13)

The test set has 41 unseen events and 2,838 station records.

| Metric (ln units unless noted) | Baseline | After physics fine-tuning |
|---|---|---|
| PSA R² (pooled / mean per period) | 0.875 / 0.852 | 0.873 / 0.851 |
| PSA RMSE (ln / log₁₀) | 0.946 / 0.411 | 0.952 / 0.414 |
| PGA R² | 0.858 | 0.849 |
| PGA RMSE (ln / log₁₀) | 0.888 / 0.386 | 0.916 / 0.398 |
| PGA σ / τ / φ | — | 0.923 / 0.904 / 0.185 |

Physics fine-tuning **slightly reduced** accuracy, a pattern also seen in Phase 4.

<figure><img src="results/plots/gnn/12_earthquake_station_map.png"><figcaption>Figure 2. NGA-West2 earthquakes and recording stations used to build the GNN graphs.</figcaption></figure>

<figure><img src="results/plots/gnn/02_regression_pga.png" class="half"><img src="results/plots/gnn/03_regression_psa.png" class="half"><figcaption>Figure 3. GNN (NGA-West2): observed vs predicted ln PGA (top) and ln PSA over all 90 periods (bottom) on the test events.</figcaption></figure>

<figure><img src="results/plots/gnn/05_attenuation_pga.png"><figcaption>Figure 4. GNN PGA attenuation curves by site class against all 15,477 screened records. The curves are smooth and ordered by magnitude, but they steepen beyond about 100 km, and the M6.5 and M7.5 curves converge near 500 km on soft soil.</figcaption></figure>

<figure><img src="results/plots/gnn/04_attenuation_psa.png"><figcaption>Figure 5. GNN PSA attenuation curves at T = 0.01, 0.1, 0.5 and 1.0 s, by site class.</figcaption></figure>

<figure><img src="results/plots/gnn/08_sigma_decomposition.png" class="half"><img src="results/plots/gnn/11_per_period_performance.png" class="half"><figcaption>Figure 6. GNN σ decomposition across periods (top) and per-period test metrics (bottom).</figcaption></figure>

---

## 10. Phase 6: GNN transfer learning to the Himalaya (Sep–Oct 2026)

### 10.1 Pipeline (`gnn_him.ipynb`)

**Graphs without coordinates.** `India_ResP.csv` gives station codes but no latitude or longitude. Neighbours are therefore found by $k$-NN in the distance space $[R_{jb}, R_{epi}]$. The edge attributes are $[\,|\Delta R_{jb}|, |\Delta V_{s30}|, |\Delta R_{epi}|\,]$, which keeps the 3-dimensional edge input the backbone expects.

**Training stages:**

- **Stage 0 (zero-shot).** Evaluate the NGA model directly.
- **Stage 1 (head adaptation).** Freeze `conv1`, `conv2` and both edge networks; train only the readout heads. The notebook uses Adam with learning rate 5e-4, weight decay 1e-4 and ReduceLROnPlateau.
- **Stage 2 (anchored physics fine-tuning).** Unfreeze everything, with different learning rates: backbone 1e-5, heads 1e-4. The loss is:

$$\mathcal{L} = \mathcal{L}_{\text{DualMSE}} + \lambda_{\text{phys}}\mathcal{L}_{\text{PINN}} + \lambda_{\text{anchor}}\|\theta_{\text{bb}}-\theta_{\text{bb}}^{\text{NGA}}\|^2 + \lambda_{\text{head}}\|\theta_{\text{head}}-\theta_{\text{head}}^{\text{NGA}}\|^2$$

  The notebook sets $\lambda_{\text{phys}} = 6.0$, $\lambda_{\text{anchor}} = 2.0$ and $\lambda_{\text{head}} = 1.0$, and trains for 30 epochs. *The docs describe $\lambda_{\text{phys}} = 0.20$, a head learning rate of 2e-4 and no head anchor. The code is what ran.*

**Physics loss upgraded and vectorised.** The new loss adds distance-decay, curvature and magnitude-monotonicity terms to the site and mechanism terms. All probes are evaluated in one batched pass over disconnected 3-node rings, which the work log reports as about 50× faster than the earlier loop.

**Checkpoint selection.** A checkpoint was kept only if it improved validation loss **and** passed both the distance-monotonicity check and the mechanism-ordering check.

### 10.2 Problems diagnosed and fixed

1. **Zero variance in the normal-fault feature.** The Himalayan training data has no normal faults, so standardising inputs on that data alone gives a standard deviation of 1e-8. A normal-fault probe then becomes 10⁸ after scaling, and predictions collapse to 0 g. **Fix:** keep the NGA input normalisation and re-estimate only the target normalisation on Himalayan data.
2. **Buffer aliasing.** `register_buffer` kept a reference to the `norm_stats` tensors, so `load_state_dict` silently overwrote them in place. **Fix:** register explicit copies and save them in the checkpoint.
3. **Mismatched plot settings.** Curves were plotted for rock and strike-slip, but the data is mostly class A/B rock with 94% thrust faulting. Curves are now evaluated at the median $V_{s30}$ of each site bin and with a representative mechanism.

### 10.3 Results (re-verified)

| Metric (ln) | Zero-shot NGA GNN | Himalayan transfer GNN |
|---|---|---|
| PSA R², pooled | −0.809 | **0.557** |
| PSA R², mean per period | −2.89 | **0.096** |
| PSA RMSE | 2.720 | 1.346 |
| PSA bias (obs − pred) | +1.80 | −0.113 |
| PGA R² | −3.954 | **−0.001** |
| PGA RMSE | 2.806 | 1.261 |

How to read this table:

- **Transfer removes the large regional bias.** The NGA model underpredicts the recorded Himalayan motions by a factor of $e^{1.8}\approx 6$ (bias is observed minus predicted, so a positive bias means the predictions are too low). After transfer the bias is close to zero and RMSE is halved.
- **Pooled R² of 0.56 overstates the skill.** Pooling all periods together lets the model's reproduction of the average spectral shape count as skill. At any single period, R² is about 0.10, and for PGA it is about 0. That means the model predicts little better than the regional mean.
- **The test set is tiny** (9 events, 68 records), so these numbers are very uncertain.

<figure><img src="results/plots/gnn_him/03_attenuation_pga.png"><figcaption>Figure 7. Himalayan transfer GNN: PGA attenuation curves. There are no soft-soil records (left panel), because the dataset has only classes A–C. Curves are smooth and ordered, but for M ≤ 6 events at 50–100 km on class C sites, the M5.5 curve lies above most of the recorded data.</figcaption></figure>

<figure><img src="results/plots/gnn_him/01_regression_psa.png" class="half"><img src="results/plots/gnn_him/09_per_period_performance.png" class="half"><figcaption>Figure 8. Himalayan transfer GNN: observed vs predicted ln PSA (top) and per-period metrics (bottom).</figcaption></figure>

---

## 11. Phase 7: TabNet rebuilt from scratch on NGA-West2 (Oct 2026)

### 11.1 Package (`src/tabnet/`)

| Module | Responsibility |
|---|---|
| `dataset.py` | Screening as in Section 4.2, with the correct NGA mechanism codes; `log10` features and targets; event-level split; `TabNetDataBundle`, which holds the scalers and `df_clean` |
| `model.py` | `build_tabnet_regressor` ($n_d=n_a=32$, 3 steps, γ = 1.3, $\lambda_{\text{sparse}}$ = 1e-3, momentum 0.02); save/load the model together with its scaler statistics; `predict_tabnet` |
| `loss.py` | `LogDomainMSELoss`, `TabNetPhysicsLoss` (6 terms), `SpectralSmoothnessLoss` |
| `trainer.py` | `train_tabnet_staged`: AdamW, gradient clipping at 2.0, early stopping |
| `metrics.py` | R², RMSE and bias; residuals; per-period metrics |

The model is small: **82,608 parameters**, compared with 1.2 M for the GNN.

### 11.2 Physics loss (`TabNetPhysicsLoss`)

$$\mathcal{L}_{\text{phys}} = 3.5\,\mathcal{L}_{\text{dist}} + 3.0\,\mathcal{L}_{\text{mag}} + 3.0\,\mathcal{L}_{\text{near}} + 3.0\,\mathcal{L}_{\text{soil}} + 2.5\,\mathcal{L}_{\text{fault}} + 0.5\,\mathcal{L}_{\text{smooth}}$$

| Term | Probe grid | Hinge margin |
|---|---|---|
| Distance | 25 log-spaced $R_{jb}$ from 1 to 500 km × 5 $V_{s30}$ × 4 $M_w$ × 4 mechanism settings (SS, RS, NM and the mixture 0.65/0.32/0.03) | 0.002 |
| Magnitude | $M_w$ from 4.5 to 8.0 (15 values) × 5 distances × 2 $V_{s30}$ | 0.015 |
| Near-field pairs | $R_{jb}$ ∈ {1.5, 3, 7, 15} km; pairs (5.5, 6.5) and (6.5, 7.5) | 0.025 |
| Soil | 7 $V_{s30}$ values from 150 to 1500 m/s × 3 $M_w$ × 6 distances | 0.005 |
| Fault | RS ≥ SS ≥ NM | 0.02 |
| Smoothness | Squared second difference across periods | — |

An earlier version also had a curvature term. Its weight is now 0, because it conflicted with the physical change from body-wave to surface-wave spreading.

**Batch-norm handling.** TabNet uses Ghost BatchNorm, which fails on probe batches of 3–4 rows and would also corrupt the running statistics. The network is therefore switched to `eval()` for the probe pass only. Autograd still runs, so physics gradients flow back to all weights:

```python
was_training = network.training
network.eval()                      # use frozen running statistics
try:
    y_pred_norm, _ = network(x_norm)
finally:
    if was_training:
        network.train()
```

### 11.3 Training history (`results/models/tabnet/tabnet_nga_history.csv`)

Training ran in two stages of 45 epochs each:

- **Stage 1:** learning rate 3e-3, $\lambda_{\text{phys}} = 1$.
- **Stage 2:** learning rate 5e-4, $\lambda_{\text{phys}} = 3.5$.

The physics penalty fell from 39.7 to 2e-4. The final validation data loss is 0.160 in standardised units.

### 11.4 Issues solved in this phase

1. **Feature order.** Legacy code put $M_w$ first. When the plots passed $R_{jb} = 20$, the model read it as magnitude 20. `FEATURE_COLS` is now fixed to the plotting order.
2. **Log base mismatch in the plots.** Synthetic grids used `np.log` for TabNet, whose features are log₁₀. This scaled the distance and velocity inputs by 2.3 and pushed them more than 5σ outside the training range. The fix detects the model type with `_is_tabnet(model)` and uses `np.log10` for TabNet.
3. **Wiggles and soil inversions (milestone 2).** Turning physics on from epoch 1, using denser probes and using linear rather than squared hinges removed dips at 10–30 km and a soft-soil inversion at T > 1 s.
4. **Scatter density.** The plots now show all 15,477 records, not only the 1,606 test records, so they match the GNN plots.

### 11.5 Results (re-verified)

The test set has 61 unseen events and 1,606 records, in log₁₀ units.

| | Overall (91 outputs) | PGA | PSA (90 periods) |
|---|---|---|---|
| R², mean per output | **0.8931** | **0.9080** | 0.8929 |
| R², pooled | 0.9059 | 0.9080 | 0.9059 |
| RMSE | 0.4061 | 0.3678 | 0.4065 |
| Bias (obs − pred) | +0.034 | +0.024 | +0.034 |

These match the work log's milestone-2 numbers. The milestone-1 figure of 0.8939, which the earlier report quotes, belongs to a checkpoint that has since been overwritten.

<figure><img src="results/plots/tabnet_nga/01_training_validation_loss.png" class="half"><img src="results/plots/tabnet_nga/02_regression_pga.png" class="half"><figcaption>Figure 9. TabNet: two-stage training history (top) and test-set PGA scatter (bottom).</figcaption></figure>

<figure><img src="results/plots/tabnet_nga/05_attenuation_pga.png"><figcaption>Figure 10. TabNet PGA attenuation curves. They decay smoothly and are ordered by magnitude, but the median curves (especially M7.5 on soft soil) sit below the centre of the recorded data. This is the same tendency the July review identified. The near-source slope is gentler than the GNN's.</figcaption></figure>

<figure><img src="results/plots/tabnet_nga/08_sensitivity_spectra.png" class="half"><img src="results/plots/tabnet_nga/10_per_period_performance.png" class="half"><figcaption>Figure 11. TabNet response-spectrum sensitivity to M<sub>w</sub>, R<sub>jb</sub>, V<sub>s30</sub> and mechanism (top), and per-period test performance (bottom).</figcaption></figure>

---

## 12. Physics constraints: how they are enforced

| Constraint | Phase 4 TabNet | GNN, NGA | GNN, Himalaya | TabNet, Phase 7 |
|---|---|---|---|---|
| Distance monotonicity | ✔ | — (smooth activations only) | ✔ | ✔ dense |
| Far-field curvature | ✔ | — | ✔ | weight 0 |
| Magnitude monotonicity | ✔ | — | ✔ | ✔ |
| Near-field magnitude pairs | ✔ | — | — | ✔ |
| Soil ordering | — | ✔ | ✔ | ✔ dense |
| Mechanism ordering | — | ✔ (affected by the encoding bug in 14.1) | ✔ | ✔ |
| Spectral smoothness | ✔ | — | — | ✔ |
| Anchor to source model | removed | — | ✔ (weights) | — |

All of these are **soft penalties on probe points**. A violation at an input the probes never visit is not penalised, so passing the training probes does not guarantee the behaviour holds everywhere. Section 13.4 measures how far it does.

---

## 13. Independent re-verification of the current models

For this report, every saved checkpoint was reloaded and re-scored with the repository's own data pipelines (seed 42). The scripts were kept outside the repository. The test suite was also re-run: **39 passed** (`pytest tests`, conda base environment with PyTorch 2.13 + CUDA and PyG 2.8).

### 13.1 Two R² definitions

- **Pooled R²** treats all records × periods as one sample. It counts reproducing the average spectral shape as skill, so it is higher. The GNN code reports this one.
- **Mean per-period R²** is computed separately for each output and then averaged. It measures skill at each period. sklearn's default, which the TabNet code reports, is this one.

### 13.2 Like-for-like comparison on each model's own test set

| | TabNet NGA | GNN NGA |
|---|---|---|
| Test events / records | 61 / 1,606 | 41 / 2,838 |
| PSA R², mean per period | **0.893** | 0.851 |
| PSA R², pooled | **0.906** | 0.873 |
| PSA RMSE (log₁₀) | **0.407** | 0.414 |
| PGA R² | **0.908** | 0.849 |
| PGA RMSE (log₁₀) | **0.368** | 0.398 |
| Parameters | 82,608 | 1,203,419 |

The two models' **RMSEs are almost equal** once expressed in the same units. The "0.95 vs 0.41" difference in earlier documents was ln vs log₁₀.

### 13.3 Head-to-head on shared events

The two pipelines split events differently: 36 of the GNN's 41 test events are in TabNet's training or validation data. Only **5 events (90 records)** are unseen by both. On those, scoring TabNet with correct mechanism flags:

| | PSA R² (pooled) | PSA R² (mean per period) | PGA R² |
|---|---|---|---|
| GNN | 0.892 | 0.829 | 0.778 |
| TabNet | 0.786 | 0.736 | 0.804 |

The results are mixed and the sample is too small to decide which model is better. **A fair comparison needs one shared event split.**

### 13.4 Physics compliance over all 91 outputs

The probes covered $R_{jb}$ from 1.5 to 300 km (40 log-spaced points); $V_{s30}$ of 270, 480 and 760 m/s; $M_w$ of 5.5, 6.5 and 7.5; and all three mechanism flags.

| Check | TabNet NGA | GNN NGA | GNN Himalaya |
|---|---|---|---|
| Monotonic distance curves, 1.5–300 km | 96.8% | 99.8% | 99.2% |
| Monotonic distance curves, 1.5–500 km | 91.2% | 99.7% | 99.2% |
| Magnitude ordering 7.5 > 6.5 > 5.5 | **74.7%** (SS 100%, RS 100%, NM 24%) | 100% | 99.96% |
| Soil ordering 150 > 360 > 760 > 1100 | 92.7% | 99.9% | 99.7% |
| Mechanism ordering RS ≥ SS ≥ NM | **72.1%** (mostly NM > SS) | 54.5%* | 89.2% |
| PGA (g) at $R$ = 20 km, $V_{s30}$ = 760, M6.5: RS / SS / NM | 0.089 / 0.064 / 0.038 | 0.117 / 0.040 / 0.067* | 0.061 / 0.045 / 0.028 |

\*Because of the encoding bug in 14.1, the GNN-NGA mechanism inputs do not mean what their labels say.

The TabNet notebook's own physics check covers PGA, strike-slip only, which is the slice that passes 100%. The docs' "100% pass" claim should be read as applying to that slice only.

**Near-source behaviour.** PGA (g) at $V_{s30}$ = 480 m/s, strike-slip, for $R_{jb}$ = 0.1 / 1 / 10 km:

- **TabNet:** M5.5 0.27 / 0.21 / 0.09; M7.5 0.43 / 0.33 / 0.18.
- **GNN:** M5.5 0.37 / 0.18 / 0.07; M7.5 0.94 / 0.44 / 0.19.

Below 1 km, TabNet rises only moderately (about 1.3× for M7.5), which is close to the expected near-source saturation. The GNN roughly doubles over the same range (0.44 → 0.94 g), so it does not saturate. The official plots start at 10 km, which hides this region and its 716 recordings.

---

## 14. Issues found during verification

### 14.1 GNN mechanism encoding is shifted by one code (high severity)

In NGA-West2, `Mechanism Based on Rake Angle` uses 0 = strike-slip, 1 = normal, 2 = reverse, 3 = reverse-oblique and 4 = normal-oblique. TabNet decodes this correctly (`src/tabnet/dataset.py:114-116`). The GNN does not (`src/gnn/dataset.py:177-179`):

```python
df_clean['fault_SS'] = (fault_raw == 1)   # 1 is NORMAL
df_clean['fault_NM'] = (fault_raw == 2)   # 2 is REVERSE
df_clean['fault_RS'] = (fault_raw == 3)   # 3 is REVERSE-OBLIQUE
```

The flatfile's own `Rake Angle (deg)` column confirms the code meanings. Over all 21,540 records with valid rake:

| Code | Records | Median rake | Rake range | Meaning |
|---|---|---|---|---|
| 0 | 12,596 | 0° | −180° to 355° (near 0° or ±180°) | strike-slip |
| 1 | 603 | −90° | −118° to −65° | normal |
| 2 | 5,081 | +97° | +60° to +117° | reverse |
| 3 | 2,222 | +138° | +46° to +150° | reverse-oblique |
| 4 | 1,001 | −128° | −150° to −32° | normal-oblique |

The GNN mapping is also implausible on its face: it would mean a California-dominated database has only 399 strike-slip records.

What the GNN mapping does to the screened records:

| True mechanism (code) | Records | GNN flags |
|---|---|---|
| Strike-slip (0) | 8,228 (53%) | none (0, 0, 0) |
| Normal (1) | 399 | "SS" |
| Reverse (2) | 4,541 | "NM" |
| Reverse-oblique (3) | 1,722 | "RS" |
| Normal-oblique (4) | 587 | none |

**Consequences:**

- The GNN's mechanism probes and "representative fault mixture" statistics are mislabelled. The September work-log claim that normal faults dominate NGA records above M6 (67%) is an artefact of this bug.
- The NGA physics loss "RS ≥ SS ≥ NM" actually enforces *reverse-oblique ≥ normal ≥ reverse*.
- The Himalayan pipeline (`clean_india_resp`) maps mechanism strings correctly, so the backbone's learned meaning of each flag differs from the regional data.

**Fix:** copy TabNet's mapping, then retrain both GNNs.

### 14.2 TabNet physics compliance is overstated (medium)

See 13.4. Most magnitude-ordering failures happen with the normal-fault flag set. That is only about 8% of the training data, though the physics loss does probe it. Raising the weight on the NM probes, or adding the RS/NM mechanisms to the near-field pair term, should help.

### 14.3 Himalaya GNN metrics in the docs do not match the checkpoint (medium)

The docs report PGA R² 0.2016, RMSE 1.126 and bias −0.094. The saved `seismic_gnn_him.pt` gives PGA R² −0.001, RMSE 1.261 and bias −0.142. The PSA numbers do match (0.5565, 1.346, −0.113). The notebook has `RETRAIN = True` and no saved outputs, so the checkpoint was probably overwritten by a later run.

### 14.4 Smaller issues

- **Mismatched hyper-parameters.** `gnn_him.ipynb` Stage 2 uses $\lambda_{\text{phys}}$ = 6, a head anchor and head learning rate 1e-4. The docs say $\lambda_{\text{phys}}$ = 0.2 and head learning rate 2e-4.
- **Unusual σ split.** For the GNN, $\tau \gg \phi$: 0.90 vs 0.18 on NGA, and 1.09 vs 0.16 on the Himalaya. Published GMMs usually have $\phi \gtrsim \tau$, with φ about 0.5–0.6 in ln units. This should be checked, for example by re-computing φ with a mixed-effects fit, before the σ results are quoted.
- **R² definitions differ** between packages (13.1). Documents quote GNN and TabNet R² side by side without saying so.
- **Test-count claims vary across documents** (13, 14, 16, 20, 23, 24, 25, 37 and 39). The current suite has 39 tests, and all pass.
- **Outdated pointers.** `docs/project_report.md` links images in a folder outside the repository and quotes GNN layer sizes of 64/32 (actual: 256/128). `AGENTS.md` still says `src/tabnet/` and `src/gnn/` are empty.

---

## 15. Limitations and recommended next steps

**Limitations**

1. The Himalayan test set (9 events, 68 records) is too small for confident conclusions. There is no soft-soil data, and $V_{s30}$ comes from fixed class proxies.
2. GNN and TabNet use different event splits, so their test scores are not directly comparable.
3. Physics constraints are soft penalties on probe grids, and each time they were added they reduced the data fit.
4. The plots start at 10 km, which hides the near-source behaviour.

**Recommended next steps, in priority order**

1. **Fix the GNN mechanism mapping (14.1)** and retrain `seismic_gnn.pt` and `seismic_gnn_him.pt`. Add a unit test that checks the 0–4 code mapping.
2. **Use one shared event split** (the same EQID lists) for every model, and report both R² definitions and RMSE in log₁₀.
3. **Run the TabNet Himalaya transfer** (`tabnet_him`), as planned in the TabNet work log. Keep the NGA input scalers, re-estimate target scalers on the regional data, and train in stages.
4. **Extend the physics checks** in the notebooks and tests to all 91 outputs and all mechanisms, and add NM-specific probe weight.
5. **Show the near field:** set `rjb_min` to about 0.1–1 km, and add a saturation probe so the GNN's near-source rise is penalised.
6. **Check the σ decomposition** against a mixed-effects estimate.
7. **Consider an ensemble or hybrid model** that combines TabNet's per-period accuracy with the GNN's spatial context, once both use a shared split.

---

## 16. Appendix A: repository map

```
ce6018/
├── AGENTS.md, README.md          project rules and overview
├── gnn_nga.ipynb                 GNN training & evaluation on NGA-West2 (18 cells)
├── gnn_him.ipynb                 GNN transfer to the Himalaya (17 cells)
├── tabnet_nga.ipynb              TabNet training & evaluation on NGA-West2 (15 cells)
├── dataset/                      NGA-West2 xlsx, HimData-2.csv, India_ResP.csv
├── src/
│   ├── gnn/      dataset.py model.py loss.py trainer.py metrics.py
│   ├── tabnet/   dataset.py model.py loss.py trainer.py metrics.py
│   ├── plotting/ attenuation, spectra, residuals, regression, sigma, map, performance,
│   │             explain (SHAP), tables, eda, kit, config.py, run_plots.py
│   ├── data_loader.py, utils.py   unified loader used by the universal plotting suite
├── tests/        gnn/ (6 files) tabnet/ (4) plotting/ (1): 39 tests
├── results/
│   ├── models/gnn/      seismic_gnn.pt, seismic_gnn_him.pt
│   ├── models/tabnet/   seismic_tabnet_nga.zip (+ metadata, history), legacy source/transfer zips
│   ├── plots/gnn, gnn_him, tabnet_nga   current diagnostic figures
│   ├── main/gnn_nga                     older (7 Sep) GNN figures
│   ├── tabnet-himalaya2/, tabnetv2/     Phase 2 and Phase 4 artefacts
├── others/       reference GNN notebook, legacy TabNet notebooks, Optuna trials, limitations.md
└── docs/         gnn/, tabnet/ (current), legacy_docs/ (Phases 1–4), this report
```

## 17. Appendix B: how to reproduce

```bash
# Environment used for verification: miniconda base, Python 3.11,
# torch 2.13+cu126, torch-geometric 2.8, pytorch-tabnet, python-calamine
python -m pytest tests -q                 # 39 passed

jupyter nbconvert --execute gnn_nga.ipynb      # set RETRAIN=False to only evaluate
jupyter nbconvert --execute gnn_him.ipynb      # needs results/models/gnn/seismic_gnn.pt
jupyter nbconvert --execute tabnet_nga.ipynb   # RETRAIN=False loads seismic_tabnet_nga.zip

# Universal plotting suite for any checkpoint
#   edit src/plotting/config.py: ACTIVE_MODEL_PATH, MODEL_TYPE, DATASET_TYPE
python src/plotting/run_plots.py
```

Every model uses a random seed of 42 and an event-level 70/15/15 split.

## 18. Appendix C: provenance of every number

| Numbers | Source |
|---|---|
| Sections 9.5, 10.3, 11.5, 13 | Re-computed for this report from the saved checkpoints (31 Oct 2026) |
| GNN training log, σ/τ/φ for NGA | Saved outputs of `gnn_nga.ipynb` |
| Himalaya σ (1.103 / 1.091 / 0.164) | `docs/gnn/work_log.md` (30 Sep); not re-computed |
| Phases 1 and 3 | Saved outputs of notebooks recovered from git (`tutorial*.ipynb`, `notebooks/0X_*.ipynb`) |
| Phase 2 | `results/tabnet-himalaya2/test_experiment_metrics.json`; Kaggle notebook outputs |
| Phase 4 | `results/tabnetv2/*/final_metrics.json`; `others/tabnet_old/*.ipynb` |
| GNN architecture search | Saved outputs of `others/gnn/GNN.ipynb` |
| Timeline and contributors | `git log`, `git shortlog` |
