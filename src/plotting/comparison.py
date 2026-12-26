"""
Model-agnostic diagnostic plots for comparing GMMs (TabNet, GNN, baselines).

Every function works through the predictor interface of src/pipelines/predictors.py
(`predict_frame(df)` and `scenario(rjb, vs30, mw, fault)`, both returning ln Y ordered
[PGA, PSA(T1..T90)]), so all models are drawn through exactly the same code path.
"""

from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.features import PSA_COLS, period_seconds

T_S = period_seconds(PSA_COLS)
LINESTYLES = ['-', '--', ':', '-.']
MAG_COLORS = {4.5: '#2c7c3f', 5.5: '#1f4e79', 6.5: '#c05621', 7.5: '#8b1e1e'}
MW_BINS = [(5.0, 6.0, '#6baed6'), (6.0, 7.0, '#fdae6b'), (7.0, 8.0, '#d94747')]
VS_BINS = [('Vs30 < 360 m/s', 0, 360), ('360 ≤ Vs30 < 760 m/s', 360, 760), ('Vs30 ≥ 760 m/s', 760, 1e9)]
# India_ResP: Vs30 is a class proxy (C = 523.1, B = 1067.7, A = 1500 m/s); M 4-7.8
INDIA_VS_BINS = [('Site class C (Vs30 523 m/s)', 400, 700), ('Site class B (Vs30 1068 m/s)', 700, 1200),
                 ('Site class A (Vs30 1500 m/s)', 1200, 1e9)]
INDIA_MW_BINS = [(4.0, 5.0, '#a1d99b')] + MW_BINS


def _out_index(target: Union[str, float]) -> int:
    """'PGA' -> 0, a period in seconds -> index of the nearest PSA column (+1 for PGA)."""
    if isinstance(target, str) and target.upper() == 'PGA':
        return 0
    return int(np.argmin(np.abs(T_S - float(target)))) + 1


def _label(target) -> str:
    return 'PGA' if isinstance(target, str) else f'PSA(T = {T_S[_out_index(target) - 1]:g} s)'


def _data_col(target) -> str:
    return 'PGA' if isinstance(target, str) else PSA_COLS[_out_index(target) - 1]


def mechanism_mix(df: pd.DataFrame) -> np.ndarray:
    """Dataset-average fault flags [SS, RS, NM] (curves then represent the catalogue's mix)."""
    f = df[['fault_SS', 'fault_RS', 'fault_NM']].mean().to_numpy()
    return f / f.sum()


def plot_attenuation_models(
    predictors: Dict[str, object],
    df: pd.DataFrame,
    targets: Sequence = ('PGA', 0.1, 0.5, 1.0),
    mags: Sequence[float] = (5.5, 6.5, 7.5),
    rjb_range=(1.0, 300.0),
    fault: Optional[np.ndarray] = None,
    title: str = '',
    save_path: Optional[str] = None,
    vs_bins: Optional[list] = None,
    mw_bins: Optional[list] = None,
) -> plt.Figure:
    """
    Rows = intensity measures, columns = Vs30 bins (`vs_bins`, default NGA bins; use INDIA_VS_BINS
    for India_ResP site classes). Recorded data are scattered by magnitude bin (`mw_bins`);
    each model's median curves (one per magnitude) use its own line style. Curves are
    evaluated at the median Vs30 of the records in the bin and the catalogue's mechanism mix.
    """
    fault = mechanism_mix(df) if fault is None else np.asarray(fault, dtype=float)
    vs_bins = vs_bins or VS_BINS
    mw_bins = mw_bins or MW_BINS
    r = np.geomspace(*rjb_range, 80)
    fig, axes = plt.subplots(len(targets), len(vs_bins), figsize=(14, 3.3 * len(targets)),
                             sharex=True, sharey='row', squeeze=False)
    for i, tgt in enumerate(targets):
        j_out, col = _out_index(tgt), _data_col(tgt)
        for j, (vs_label, lo, hi) in enumerate(vs_bins):
            ax = axes[i, j]
            sub = df[(df['Vs30'] >= lo) & (df['Vs30'] < hi)]
            for mlo, mhi, c in mw_bins:
                s = sub[(sub['Mw'] > mlo) & (sub['Mw'] <= mhi)]
                ax.scatter(s['Rjb'], s[col], s=6, color=c, alpha=0.35, edgecolors='none',
                           label=f'Recorded {mlo:g}<Mw≤{mhi:g}' if (i == 0 and j == 0) else None)
            vs_eval = float(sub['Vs30'].median()) if len(sub) else 0.5 * (lo + min(hi, 1500))
            for k, (name, pred) in enumerate(predictors.items()):
                for m in mags:
                    y = pred.scenario(r, np.full_like(r, vs_eval), np.full_like(r, m), np.tile(fault, (len(r), 1)))
                    ax.plot(r, np.exp(y[:, j_out]), LINESTYLES[k % 4], color=MAG_COLORS.get(m, 'k'), lw=2,
                            label=f'{name} Mw {m:g}' if (i == 0 and j == 0) else None)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(True, which='both', alpha=0.25)
            if i == 0:
                ax.set_title(f'{vs_label}', fontsize=11, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{_label(tgt)} (g)')
            if i == len(targets) - 1:
                ax.set_xlabel('Rjb (km)')
            ax.text(0.97, 0.95, f'Vs30 = {vs_eval:.0f}', transform=ax.transAxes, ha='right', va='top', fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=6, fontsize=8, frameon=False)
    fig.suptitle(title, fontweight='bold')
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_spectra_sensitivity(
    predictors: Dict[str, object],
    base=dict(mw=6.5, rjb=20.0, vs30=450.0),
    fault: Sequence[float] = (1.0, 0.0, 0.0),
    title: str = '',
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Median spectra while varying Mw, Rjb, Vs30 and mechanism one at a time."""
    panels = [('Mw', [4.5, 5.5, 6.5, 7.5]), ('Rjb (km)', [1, 10, 30, 100, 300]),
              ('Vs30 (m/s)', [200, 360, 760, 1100]), ('mechanism', ['SS', 'RS', 'NM'])]
    mech = {'SS': [1, 0, 0], 'RS': [0, 1, 0], 'NM': [0, 0, 1]}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (name, values) in zip(axes.ravel(), panels):
        cmap = plt.get_cmap('viridis', len(values) + 1)
        for v_i, v in enumerate(values):
            mw, rjb, vs, f = base['mw'], base['rjb'], base['vs30'], list(fault)
            if name == 'Mw':
                mw = v
            elif name.startswith('Rjb'):
                rjb = v
            elif name.startswith('Vs30'):
                vs = v
            else:
                f = mech[v]
            for k, (label, pred) in enumerate(predictors.items()):
                y = pred.scenario(np.array([rjb], float), np.array([vs], float), np.array([mw], float), np.array([f], float))
                ax.plot(T_S, np.exp(y[0, 1:]), LINESTYLES[k % 4], color=cmap(v_i), lw=2,
                        label=f'{v}' if k == 0 else None)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Period T (s)')
        ax.set_ylabel('PSA (g)')
        ax.set_title(f'Varying {name}', fontweight='bold')
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(title=name, fontsize=8)
    styles = ', '.join(f"{LINESTYLES[k % 4]!r} = {n}" for k, n in enumerate(predictors))
    fig.suptitle(f"{title}  (base: Mw {base['mw']}, Rjb {base['rjb']} km, Vs30 {base['vs30']} m/s; lines {styles})",
                 fontweight='bold', fontsize=11)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_metric_spectra(per_output: Dict[str, pd.DataFrame], title: str = '',
                        save_path: Optional[str] = None) -> plt.Figure:
    """RMSE, bias, R² and tau/phi versus period for several models (PGA plotted at T = 0.005 s)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for k, (name, d) in enumerate(per_output.items()):
        t = np.where(d['period_s'] == 0, 0.005, d['period_s'])
        ls = LINESTYLES[k % 4]
        axes[0, 0].plot(t, d['rmse_ln'], ls, lw=2, label=name)
        axes[0, 1].plot(t, d['bias_ln'], ls, lw=2, label=name)
        axes[1, 0].plot(t, d['r2'], ls, lw=2, label=name)
        if 'tau' in d:
            axes[1, 1].plot(t, d['phi'], ls, color='tab:blue', lw=2, label=f'{name} φ (within)')
            axes[1, 1].plot(t, d['tau'], ls, color='tab:red', lw=2, label=f'{name} τ (between)')
    for ax, lab in zip(axes.ravel(), ['RMSE (ln)', 'Bias = obs − pred (ln)', 'R²', 'Std. dev. (ln)']):
        ax.set_xscale('log')
        ax.set_ylabel(lab)
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(fontsize=8)
    axes[0, 1].axhline(0, color='k', lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel('Period T (s)  [PGA at 0.005 s]')
    fig.suptitle(title, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_physics_audit(audits: Dict[str, pd.DataFrame], title: str = 'Physics audit',
                       save_path: Optional[str] = None) -> plt.Figure:
    """Grouped bars of pass rate per rule."""
    rules = list(next(iter(audits.values()))['rule'])
    x = np.arange(len(rules))
    w = 0.8 / len(audits)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k, (name, a) in enumerate(audits.items()):
        vals = a.set_index('rule').loc[rules, 'pass_rate'].to_numpy() * 100
        ax.bar(x + (k - (len(audits) - 1) / 2) * w, vals, w, label=name)
    ax.axhline(98, color='k', ls='--', lw=1, label='98 % acceptance')
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace('_', ' ', 1).replace('_', ' ') for r in rules], rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('Pass rate (%)')
    ax.set_ylim(min(80, ax.get_ylim()[0]), 100.5)
    ax.legend(fontsize=9)
    ax.set_title(title, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_obs_vs_pred(y_true_ln: np.ndarray, preds: Dict[str, np.ndarray], title: str = '',
                     save_path: Optional[str] = None) -> plt.Figure:
    """Observed vs predicted PGA and pooled PSA (log-log), one column per model."""
    fig, axes = plt.subplots(2, len(preds), figsize=(5 * len(preds), 9.5), squeeze=False)
    for k, (name, p) in enumerate(preds.items()):
        for row, (sl, lab) in enumerate([(slice(0, 1), 'PGA'), (slice(1, None), 'PSA (all periods)')]):
            ax = axes[row, k]
            yt, yp = np.exp(y_true_ln[:, sl]).ravel(), np.exp(p[:, sl]).ravel()
            ax.hexbin(yt, yp, gridsize=60, xscale='log', yscale='log', bins='log', cmap='viridis', mincnt=1)
            lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
            ax.plot(lim, lim, 'r--', lw=1.5)
            for f in (2, 0.5):
                ax.plot(lim, np.array(lim) * f, 'r:', lw=0.8)
            rmse = np.sqrt(np.mean((y_true_ln[:, sl] - p[:, sl]) ** 2))
            ax.set_title(f'{name}: {lab}\nRMSE = {rmse:.3f} ln', fontsize=10, fontweight='bold')
            ax.set_xlabel('Observed (g)')
            ax.set_ylabel('Predicted (g)')
    fig.suptitle(title, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_residual_trends(df: pd.DataFrame, residuals: Dict[str, np.ndarray], output: Union[str, float] = 'PGA',
                         features=('Mw', 'Rjb', 'Vs30'), n_bins: int = 10, title: str = '',
                         save_path: Optional[str] = None) -> plt.Figure:
    """Binned mean ± 1 std of residuals (obs − pred, ln) against each input, per model."""
    j = _out_index(output)
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4), sharey=True)
    for ax, feat in zip(np.atleast_1d(axes), features):
        x = df[feat].to_numpy(dtype=float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        centers = 0.5 * (edges[1:] + edges[:-1])
        for k, (name, r) in enumerate(residuals.items()):
            idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
            mu = np.array([r[idx == b, j].mean() if np.any(idx == b) else np.nan for b in range(len(centers))])
            sd = np.array([r[idx == b, j].std() if np.any(idx == b) else np.nan for b in range(len(centers))])
            ax.errorbar(centers * (1 + 0.02 * k), mu, yerr=sd, fmt='o' + LINESTYLES[k % 4], capsize=3, label=name)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel(feat)
        if feat in ('Rjb', 'Vs30'):
            ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(f'Residual {_label(output)} (ln)')
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(title, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig


def plot_cv_methods(summary: pd.DataFrame, metrics=('psa_rmse_ln', 'psa_r2_per_period', 'pga_r2'),
                    title: str = 'Himalaya 5-fold CV (pooled out-of-fold)', save_path: Optional[str] = None) -> plt.Figure:
    """Grouped bars: method (zeroshot/offset/scratch/transfer) x model family."""
    methods = ['zeroshot', 'offset', 'scratch', 'transfer']
    fams = list(summary['family'].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    x = np.arange(len(methods))
    w = 0.8 / len(fams)
    for ax, m in zip(axes, metrics):
        for k, fam in enumerate(fams):
            d = summary[summary['family'] == fam].set_index('method').reindex(methods)
            ax.bar(x + (k - (len(fams) - 1) / 2) * w, d[m], w, label=fam)
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_title(m, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        ax.axhline(0, color='k', lw=0.8)
    axes[0].legend()
    fig.suptitle(title, fontweight='bold')
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig
