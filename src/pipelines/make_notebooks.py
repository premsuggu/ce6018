"""
Generates the five v2 notebooks at the repository root (they only call package code):

    tabnet_nga.ipynb, gnn_nga.ipynb, tabnet_him.ipynb, gnn_him.ipynb, compare_models.ipynb

Usage (from the repo root):
    python -m src.pipelines.make_notebooks
    jupyter nbconvert --to notebook --execute --inplace <notebook>     # to render outputs
"""

import nbformat as nbf

SETUP = '''%load_ext autoreload
%autoreload 2
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from IPython.display import display
from src.common import PSA_COLS, period_seconds, target_matrix_ln
from src.evaluation import score_predictions, physics_compliance, paired_bootstrap
from src.pipelines import nga as P
from src.pipelines import himalaya as H
from src.pipelines.artifacts import load_tabnet_predictor, load_gnn_predictor, read_summary
from src.plotting import comparison as C
pd.set_option('display.precision', 4)
T_S = period_seconds(PSA_COLS)
'''


def _nb(cells):
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith('md:') else nbf.v4.new_code_cell(c) for c in cells]
    book.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    return book


def nga_notebook(family: str):
    is_tab = family == 'tabnet'
    name = 'TabNet' if is_tab else 'SeismicGNN'
    ckpt = 'tabnet_nga.zip' if is_tab else 'gnn_nga.pt'
    load = ("pred = load_tabnet_predictor(P.MODELS_DIR / 'tabnet_nga.zip')\n"
            "history = pd.read_csv(P.MODELS_DIR / 'tabnet_nga_history.csv')\n"
            "hist = {'train_data': history['train_data_loss'], 'val_data': history['val_data_loss'], "
            "'phys': history['val_phys_loss'], 'stage2_start': int((history['stage'] == 1).sum())}"
            if is_tab else
            "pred, ckpt = load_gnn_predictor(P.MODELS_DIR / 'gnn_nga.pt')\n"
            "h = ckpt['history']\n"
            "hist = {'train_data': h['train_data'], 'val_data': h['val_data'], 'phys': h['phys'], "
            "'stage2_start': ckpt['stage1_epochs']}")
    cells = [
        f'''md:# {name} on NGA-West2 (v2: GMM physics, shared protocol)

Predicts ln PGA and ln PSA at 90 periods (0.01–4 s) from Rjb, Vs30, Mw and fault mechanism.

* **Data / split:** shared cleaner and the shared event split `results/splits/nga_split.json` (identical
  records for TabNet and the GNN). See [docs/comparison/protocol.md](docs/comparison/protocol.md).
* **Physics:** rules P1–P7 of [docs/comparison/physics_constraints.md](docs/comparison/physics_constraints.md)
  (zero-margin, randomised probes in training, no fault-ordering constraint).
* **Training:** Optuna-tuned stage 1, then stage 2 with physics; λ chosen on validation (`src/pipelines/nga.py`).

`RETRAIN = False` loads `results/models/v2/{ckpt}`; `True` re-runs training (and tuning if no saved tuning).''',
        SETUP + f"\nRETRAIN = False\nPLOTS = 'results/plots/v2/{family}_nga'\nos.makedirs(PLOTS, exist_ok=True)",
        '''md:## 1. Data and shared event split''',
        '''df, split = P.load_data()
df_test = P.part(df, split, 'test')
print(f"Cleaned NGA-West2: {len(df):,} records, {df['EQID'].nunique()} events")
for k in ['train', 'val', 'test']:
    d = P.part(df, split, k)
    print(f"  {k:5s}: {len(split[k]):3d} events, {len(d):5d} records")
print('Fault flags (SS / RS / NM):', df[['fault_SS', 'fault_RS', 'fault_NM']].sum().astype(int).tolist())''',
        '''md:## 2. Model (load or train)''',
        f'''if RETRAIN or not os.path.exists(P.MODELS_DIR / '{ckpt}'):
    P.run_{family}(df, split, n_trials=20)
{load}
summary = read_summary(P.OUT_DIR / '{family}_summary.json')
print('Tuned hyper-parameters:', summary['cfg'])
print(f"Chosen lambda_phys = {{summary['lambda_phys']}} | parameters = {{summary['n_params']:,}} | training time = {{summary['train_time_s']/60:.1f}} min")
display(pd.DataFrame(summary['lambda_search']))''',
        '''fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(np.asarray(hist['train_data']), label='train data loss')
ax.plot(np.asarray(hist['val_data']), label='validation data loss')
ax.axvline(hist['stage2_start'] - 0.5, color='gray', ls='--', label='stage 2 (physics) starts')
ax2 = ax.twinx(); ax2.plot(np.asarray(hist['phys']), 'g:', label='physics penalty'); ax2.set_ylabel('physics penalty', color='g')
ax.set_xlabel('epoch'); ax.set_ylabel('standardised MSE'); ax.legend(loc='upper right'); ax.grid(alpha=0.3)
ax.set_title('Training history', fontweight='bold'); fig.tight_layout(); fig.savefig(f'{PLOTS}/01_training_history.png', dpi=150); plt.show()''',
        '''md:## 3. Test-set performance (61 unseen events)

ln units; residual = observed − predicted; σ split by mixed-effects regression (`src/evaluation/sigma.py`).''',
        f'''y_true = target_matrix_ln(df_test)
y_pred = pred.predict_frame(df_test)
scores = score_predictions(y_true, y_pred, df_test['EQID'].to_numpy(), PSA_COLS)
display(pd.Series({{k: v for k, v in scores.items() if k != 'per_output'}}).to_frame('{name} test'))''',
        f'''fig = C.plot_obs_vs_pred(y_true, {{'{name}': y_pred}}, title='{name}: observed vs predicted (test)',
                         save_path=f'{{PLOTS}}/02_obs_vs_pred.png'); plt.show()''',
        f'''fig = C.plot_metric_spectra({{'{name}': scores['per_output']}}, title='{name}: per-period test metrics and σ components',
                            save_path=f'{{PLOTS}}/03_per_period_metrics.png'); plt.show()''',
        f'''res = {{'{name}': y_true - y_pred}}
for out, tag in [('PGA', 'pga'), (1.0, 't1s')]:
    C.plot_residual_trends(df_test, res, output=out, title=f'{name}: residual trends ({{tag}})',
                           save_path=f'{{PLOTS}}/04_residuals_{{tag}}.png'); plt.show()''',
        '''md:## 4. Physical behaviour

Median curves from 1 km (near-source saturation visible) for the catalogue's mechanism mix, at the median Vs30
of each site bin, over all NGA-West2 records.''',
        f'''fig = C.plot_attenuation_models({{'{name}': pred}}, df, targets=('PGA', 0.1, 0.5, 1.0),
                                title='{name}: attenuation vs recorded NGA-West2 data',
                                save_path=f'{{PLOTS}}/05_attenuation.png'); plt.show()''',
        f'''fig = C.plot_spectra_sensitivity({{'{name}': pred}}, title='{name}', save_path=f'{{PLOTS}}/06_sensitivity_spectra.png'); plt.show()''',
        f'''audit = physics_compliance(pred.scenario, T_S)
display(audit)
fig = C.plot_physics_audit({{'{name}': audit}}, title='{name}: physics audit (dense grid, all 91 outputs, all mechanisms)',
                           save_path=f'{{PLOTS}}/07_physics_audit.png'); plt.show()''',
    ]
    if not is_tab:
        cells.append('''from src.plotting import plot_earthquake_map
fig = plot_earthquake_map(df, save_path=f'{PLOTS}/08_station_map.png'); plt.show()''')
    return _nb(cells)


def him_notebook(family: str):
    name = 'TabNet' if family == 'tabnet' else 'SeismicGNN'
    final = 'tabnet_him.zip' if family == 'tabnet' else 'gnn_him.pt'
    load_final = ("final = load_tabnet_predictor(P.MODELS_DIR / 'tabnet_him.zip')"
                  if family == 'tabnet' else
                  "final = load_gnn_predictor(P.MODELS_DIR / 'gnn_him.pt')[0]")
    return _nb([
        f'''md:# {name}: transfer learning to the Himalaya (India_ResP)

Source: the NGA-West2 {name} in `results/models/v2/`. Target: `dataset/India_ResP.csv`
(587 usable records, 113 events, 90 periods + PGA; Vs30 from site class A/B/C).

**Evaluation:** 5-fold cross-validation grouped by event (same folds for TabNet and the GNN); every record is
predicted once by a model that never saw its event. Four methods: zero-shot, zero-shot + regional offset,
scratch (India only) and transfer (two-stage fine-tuning with an L2-SP anchor and the same GMM physics).
See [docs/comparison/protocol.md](docs/comparison/protocol.md).''',
        SETUP + f"\nRETRAIN = False\nPLOTS = 'results/plots/v2/{family}_him'\nos.makedirs(PLOTS, exist_ok=True)",
        '''df, folds = H.load_data()
print(f"India_ResP: {len(df)} records, {df['EQID'].nunique()} events")
print('Events / records per fold:', [(len(f), int(df['EQID'].isin(f).sum())) for f in folds])
display(df['Vs30Sc'].value_counts().to_frame('site class')); display(df['FM_Type'].value_counts().to_frame('mechanism'))''',
        f'''if RETRAIN or not os.path.exists(H.OUT_DIR / '{family}_cv_summary.csv'):
    H.run_cv('{family}', df, folds)
if RETRAIN or not os.path.exists(P.MODELS_DIR / '{final}'):
    H.train_final('{family}', df)
cv = pd.read_csv(H.OUT_DIR / '{family}_cv_summary.csv')
cols = ['method', 'psa_rmse_ln', 'fold_psa_rmse_ln_sd', 'psa_r2_per_period', 'psa_r2_pooled', 'pga_r2', 'pga_rmse_ln',
        'psa_bias_ln', 'psa_tau_mean', 'psa_phi_mean', 'physics_min_pass']
display(cv[[c for c in cols if c in cv.columns]])''',
        f'''fig = C.plot_cv_methods(cv, title='{name}: Himalaya 5-fold CV (pooled out-of-fold)', save_path=f'{{PLOTS}}/01_cv_methods.png'); plt.show()''',
        f'''per = {{m: pd.read_csv(H.OUT_DIR / f'{family}_{{m}}_per_output.csv') for m in ['zeroshot', 'offset', 'scratch', 'transfer']}}
fig = C.plot_metric_spectra(per, title='{name}: out-of-fold per-period metrics', save_path=f'{{PLOTS}}/02_per_period_metrics.png'); plt.show()''',
        f'''y_true = np.load(H.OUT_DIR / 'oof_true_ln.npy')
oof = {{m: np.load(H.OUT_DIR / f'{family}_{{m}}_oof_pred_ln.npy') for m in ['zeroshot', 'transfer']}}
fig = C.plot_obs_vs_pred(y_true, oof, title='{name}: out-of-fold observed vs predicted', save_path=f'{{PLOTS}}/03_obs_vs_pred.png'); plt.show()
fig = C.plot_residual_trends(df, {{m: y_true - p for m, p in oof.items()}}, output='PGA', title='{name}: out-of-fold PGA residual trends',
                             save_path=f'{{PLOTS}}/04_residuals_pga.png'); plt.show()''',
        '''md:## Final regional model (trained on all Indian events)

Curves of the Himalayan model only; NGA-vs-Himalaya curves are in `compare_models.ipynb`.''',
        f'''{load_final}
fig = C.plot_attenuation_models({{'{name} Himalaya': final}}, df, targets=('PGA', 0.1, 0.5, 1.0),
                                mags=(4.5, 5.5, 6.5, 7.5), vs_bins=C.INDIA_VS_BINS, mw_bins=C.INDIA_MW_BINS,
                                title='{name} Himalaya: attenuation vs recorded India_ResP data',
                                save_path=f'{{PLOTS}}/05_attenuation.png'); plt.show()
fig = C.plot_spectra_sensitivity({{'{name} Himalaya': final}}, base=dict(mw=6.0, rjb=50.0, vs30=760.0),
                                 fault=(0.0, 1.0, 0.0), title='{name} Himalaya (thrust)', save_path=f'{{PLOTS}}/06_sensitivity_spectra.png'); plt.show()''',
        f'''audit = physics_compliance(final.scenario, T_S)
display(audit)
fig = C.plot_physics_audit({{'{name} Himalaya': audit}}, save_path=f'{{PLOTS}}/07_physics_audit.png'); plt.show()''',
    ])


def compare_notebook():
    return _nb([
        '''md:# TabNet vs SeismicGNN: like-for-like comparison

Both models use the same records, inputs, outputs, event split / CV folds, physics rules, tuning budget, training
recipe and metrics ([docs/comparison/protocol.md](docs/comparison/protocol.md)). Run the pipelines (or the four
model notebooks) first.''',
        SETUP + "\nPLOTS = 'results/plots/v2/comparison'\nos.makedirs(PLOTS, exist_ok=True)",
        '''md:## 1. NGA-West2 test set (61 events, identical records)''',
        '''df, split = P.load_data()
df_test = P.part(df, split, 'test')
tab = load_tabnet_predictor(P.MODELS_DIR / 'tabnet_nga.zip')
gnn = load_gnn_predictor(P.MODELS_DIR / 'gnn_nga.pt')[0]
preds = {'TabNet': tab, 'SeismicGNN': gnn}
y_true = target_matrix_ln(df_test)
y_pred = {k: p.predict_frame(df_test) for k, p in preds.items()}
scores = {k: score_predictions(y_true, p, df_test['EQID'].to_numpy(), PSA_COLS) for k, p in y_pred.items()}
table = pd.DataFrame({k: {m: v for m, v in s.items() if m != 'per_output'} for k, s in scores.items()})
for k in preds:
    s = read_summary(P.OUT_DIR / f"{'tabnet' if k == 'TabNet' else 'gnn'}_summary.json")
    table.loc['n_params', k], table.loc['lambda_phys', k], table.loc['train_time_min', k] = s['n_params'], s['lambda_phys'], s['train_time_s'] / 60
display(table)''',
        '''md:**Is the difference real?** Paired bootstrap over test events (resampling events keeps within-event
correlation). Negative = TabNet has the lower RMSE.''',
        '''eq = df_test['EQID'].to_numpy()
boot = pd.DataFrame({lab: paired_bootstrap(y_true, y_pred['TabNet'], y_pred['SeismicGNN'], eq, outputs=sl)
                     for lab, sl in [('PSA (90 periods)', slice(1, None)), ('PGA', slice(0, 1))]}).T
display(boot)''',
        '''fig = C.plot_metric_spectra({k: s['per_output'] for k, s in scores.items()}, title='NGA-West2 test: per-period metrics',
                            save_path=f'{PLOTS}/01_nga_per_period.png'); plt.show()
fig = C.plot_obs_vs_pred(y_true, y_pred, title='NGA-West2 test', save_path=f'{PLOTS}/02_nga_obs_vs_pred.png'); plt.show()
fig = C.plot_residual_trends(df_test, {k: y_true - p for k, p in y_pred.items()}, output='PGA', title='NGA-West2 test: PGA residuals',
                             save_path=f'{PLOTS}/03_nga_residuals_pga.png'); plt.show()''',
        '''fig = C.plot_attenuation_models(preds, df, targets=('PGA', 0.1, 1.0), title='NGA-West2: TabNet (solid) vs GNN (dashed)',
                                save_path=f'{PLOTS}/04_nga_attenuation.png'); plt.show()
fig = C.plot_spectra_sensitivity(preds, title='NGA-West2', save_path=f'{PLOTS}/05_nga_sensitivity.png'); plt.show()''',
        '''audits = {k: physics_compliance(p.scenario, T_S) for k, p in preds.items()}
display(pd.DataFrame({k: a.set_index('rule')['pass_rate'] for k, a in audits.items()}))
fig = C.plot_physics_audit(audits, title='NGA-West2 physics audit', save_path=f'{PLOTS}/06_nga_physics.png'); plt.show()''',
        '''md:## 2. Himalaya (India_ResP), 5-fold event-grouped CV''',
        '''cv = pd.concat([pd.read_csv(H.OUT_DIR / f'{f}_cv_summary.csv') for f in ['tabnet', 'gnn']], ignore_index=True)
cols = ['family', 'method', 'psa_rmse_ln', 'fold_psa_rmse_ln_sd', 'psa_r2_per_period', 'psa_r2_pooled', 'pga_r2', 'psa_bias_ln',
        'psa_tau_mean', 'psa_phi_mean', 'physics_min_pass']
display(cv[[c for c in cols if c in cv.columns]])
fig = C.plot_cv_methods(cv, save_path=f'{PLOTS}/07_him_cv.png'); plt.show()''',
        '''dfi, _ = H.load_data()
y_oof = np.load(H.OUT_DIR / 'oof_true_ln.npy')
oof = {f'{lab} transfer': np.load(H.OUT_DIR / f'{f}_transfer_oof_pred_ln.npy') for f, lab in [('tabnet', 'TabNet'), ('gnn', 'SeismicGNN')]}
boot = pd.DataFrame({lab: paired_bootstrap(y_oof, oof['TabNet transfer'], oof['SeismicGNN transfer'], dfi['EQID'].to_numpy(), outputs=sl)
                     for lab, sl in [('PSA (90 periods)', slice(1, None)), ('PGA', slice(0, 1))]}).T
display(boot)
per = {k: score_predictions(y_oof, p, dfi['EQID'].to_numpy(), PSA_COLS)['per_output'] for k, p in oof.items()}
fig = C.plot_metric_spectra(per, title='Himalaya transfer (out-of-fold)', save_path=f'{PLOTS}/08_him_per_period.png'); plt.show()''',
        '''fin = {'TabNet': load_tabnet_predictor(P.MODELS_DIR / 'tabnet_him.zip'), 'SeismicGNN': load_gnn_predictor(P.MODELS_DIR / 'gnn_him.pt')[0]}
fig = C.plot_attenuation_models(fin, dfi, targets=('PGA', 0.1, 1.0), mags=(4.5, 5.5, 6.5, 7.5),
                                vs_bins=C.INDIA_VS_BINS, mw_bins=C.INDIA_MW_BINS,
                                title='Himalaya final models: TabNet (solid) vs GNN (dashed)',
                                save_path=f'{PLOTS}/09_him_attenuation.png'); plt.show()
audits = {k: physics_compliance(p.scenario, T_S) for k, p in fin.items()}
display(pd.DataFrame({k: a.set_index('rule')['pass_rate'] for k, a in audits.items()}))
fig = C.plot_physics_audit(audits, title='Himalaya final models: physics audit', save_path=f'{PLOTS}/10_him_physics.png'); plt.show()''',
        '''md:## 3. NGA-West2 vs Himalaya curves of the same model

How regional adaptation changed each model: Himalayan model solid, NGA-West2 source dashed, drawn over the
Indian records (panels = India site classes, both models evaluated at the same Vs30 and mechanism mix).''',
        '''nga_models = {'TabNet': tab, 'SeismicGNN': gnn}
for i, (k, tag) in enumerate([('TabNet', 'tabnet'), ('SeismicGNN', 'gnn')]):
    pair = {f'{k} Himalaya': fin[k], f'{k} NGA-West2': nga_models[k]}
    C.plot_attenuation_models(pair, dfi, targets=('PGA', 0.1, 0.5, 1.0), mags=(4.5, 5.5, 6.5, 7.5),
                              vs_bins=C.INDIA_VS_BINS, mw_bins=C.INDIA_MW_BINS,
                              title=f'{k}: Himalaya (solid) vs NGA-West2 (dashed) over Indian data',
                              save_path=f'{PLOTS}/{11 + 2 * i}_{tag}_nga_vs_him_attenuation.png'); plt.show()
    C.plot_spectra_sensitivity(pair, base=dict(mw=6.0, rjb=50.0, vs30=760.0), fault=(0.0, 1.0, 0.0),
                               title=f'{k}: Himalaya vs NGA-West2 (thrust)',
                               save_path=f'{PLOTS}/{12 + 2 * i}_{tag}_nga_vs_him_spectra.png'); plt.show()''',
    ])


def main():
    nbf.write(nga_notebook('tabnet'), 'tabnet_nga.ipynb')
    nbf.write(nga_notebook('gnn'), 'gnn_nga.ipynb')
    nbf.write(him_notebook('tabnet'), 'tabnet_him.ipynb')
    nbf.write(him_notebook('gnn'), 'gnn_him.ipynb')
    nbf.write(compare_notebook(), 'compare_models.ipynb')
    print('wrote tabnet_nga, gnn_nga, tabnet_him, gnn_him, compare_models notebooks')


if __name__ == '__main__':
    main()
