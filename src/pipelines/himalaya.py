"""
Himalayan (India_ResP) transfer-learning pipeline, identical for TabNet and the GNN.

Evaluation: 5-fold cross-validation grouped by earthquake (results/splits/india_folds.json,
same folds for every method). Inside each fold the training events are further split into
train / validation (early stopping). Every record is predicted exactly once out-of-fold, and
metrics are computed on the pooled out-of-fold predictions (plus per-fold mean +/- sd).

Methods per model family (all use the same 8 inputs and 91 ln outputs):
  zeroshot  NGA-West2 model applied unchanged
  offset    zeroshot + per-output mean residual of the training events (regional bias fix)
  scratch   same architecture trained only on Indian data (with physics)
  transfer  NGA weights fine-tuned in two stages (heads, then all with L2-SP anchor) + physics
The transfer must beat the three baselines to be worthwhile.

Finally, deployable regional models are trained on all Indian events (85/15 event split
for early stopping) and saved to results/models/v2/.

Usage:
    python -m src.pipelines.himalaya --model all
"""

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from ..common.data import INDIA_PATH, load_india, target_matrix_ln
from ..common.features import PSA_COLS, period_seconds
from ..common.splits import fold_partition, load_split, make_event_folds, make_event_split, save_split
from ..evaluation import compliance_summary, physics_compliance, score_predictions
from . import nga as N
from .predictors import GNNPredictor, OffsetPredictor, TabNetPredictor

FOLDS_PATH = N.RESULTS / 'splits' / 'india_folds.json'
FINAL_SPLIT_PATH = N.RESULTS / 'splits' / 'india_final_split.json'
OUT_DIR = N.RESULTS / 'comparison' / 'himalaya'
N_FOLDS = 5
T_S = period_seconds(PSA_COLS)


def load_data():
    df = load_india(INDIA_PATH)
    if FOLDS_PATH.exists():
        folds = load_split(FOLDS_PATH)
    else:
        folds = make_event_folds(df['EQID'], n_folds=N_FOLDS, seed=N.SEED)
        save_split(folds, str(FOLDS_PATH))
    return df, folds


def part(df, events):
    return df[df['EQID'].isin(events)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Source (NGA) models
# ---------------------------------------------------------------------------
def load_source_tabnet():
    """NGA TabNet: (TabNetRegressor, scaler_X, scaler_y, tuned cfg, chosen lambda)."""
    from .artifacts import load_tabnet_predictor, read_summary
    p = load_tabnet_predictor(N.MODELS_DIR / 'tabnet_nga.zip', device=N.DEVICE)
    summary = read_summary(N.OUT_DIR / 'tabnet_summary.json')
    return p.model, p.scaler_X, p.scaler_y, summary['cfg'], summary['lambda_phys']


def load_source_gnn():
    """NGA GNN: (SeismicGNN, norm stats, tuned cfg, chosen lambda)."""
    from .artifacts import load_gnn_predictor
    p, ckpt = load_gnn_predictor(N.MODELS_DIR / 'gnn_nga.pt', device=N.DEVICE)
    return p.model, p.norm_stats, ckpt['cfg'], ckpt['lambda_phys']


# ---------------------------------------------------------------------------
# TabNet methods
# ---------------------------------------------------------------------------
def tabnet_methods(df, split, src, methods=('zeroshot', 'offset', 'scratch', 'transfer')) -> Dict[str, object]:
    """Returns {method: predictor} for one fold (train/val/test events in `split`)."""
    from ..tabnet.dataset import _add_tabnet_columns, bundle_from_split
    from ..tabnet.loss import TabNetPhysicsLoss
    from ..tabnet.model import build_tabnet_regressor
    from ..tabnet.trainer import train_tabnet_staged, train_tabnet_transfer

    model_src, sx, sy, cfg, lam = src
    dft = _add_tabnet_columns(df, PSA_COLS)
    out = {}
    zs = TabNetPredictor(model_src, sx, sy)
    out['zeroshot'] = zs
    fit = part(df, split['train'] + split['val'])
    out['offset'] = OffsetPredictor(zs, (target_matrix_ln(fit) - zs.predict_frame(fit)).mean(0))

    if 'scratch' in methods:
        # Scratch: own scalers, NGA hyper-parameters, smaller batches for ~500 records
        N.seed_all()
        b = bundle_from_split(dft, split, PSA_COLS)
        st = b.get_scaler_stats()
        m = build_tabnet_regressor({**cfg, 'virtual_batch_size': 32}, input_dim=8, output_dim=91, device=N.DEVICE)
        phys = TabNetPhysicsLoss(st['x_mean'], st['x_std'], st['y_mean'], st['y_std'], PSA_COLS)
        m, _ = train_tabnet_staged(m, b, phys, stage1_epochs=300, stage2_epochs=150, batch_size=64,
                                   stage1_lr=cfg['lr'], stage2_lr=cfg['lr'] / 10, lambda_phys=lam, patience=30,
                                   weight_decay=cfg.get('weight_decay', 1e-5), device=N.DEVICE, verbose=False)
        out['scratch'] = TabNetPredictor(m, b.scaler_X, b.scaler_y)

    # Transfer: NGA weights + NGA scalers (model starts exactly at the zero-shot prediction)
    N.seed_all()
    bt = bundle_from_split(dft, split, PSA_COLS, scaler_X=sx, scaler_y=sy)
    mt = copy.deepcopy(model_src)
    phys_t = TabNetPhysicsLoss(sx.mean_, sx.scale_, sy.mean_, sy.scale_, PSA_COLS)
    mt, _ = train_tabnet_transfer(mt, bt, phys_t, lambda_phys=lam, head_epochs=200, full_epochs=150,
                                  head_lr=3e-3, full_lr=3e-4, lambda_anchor=1.0, batch_size=64, patience=30,
                                  device=N.DEVICE)
    out['transfer'] = TabNetPredictor(mt, sx, sy)
    return out


# ---------------------------------------------------------------------------
# GNN methods
# ---------------------------------------------------------------------------
def _gnn_loaders(df, split, k, batch_size=8):
    from ..gnn.dataset import _add_gnn_columns, build_graphs, create_dataloaders, split_graphs_by_events
    graphs = build_graphs(_add_gnn_columns(df), periods=PSA_COLS, k=k)
    tr, va, te = split_graphs_by_events(graphs, split)
    return tr, create_dataloaders(tr, va, te, batch_size=batch_size)


def gnn_methods(df, split, src, methods=('zeroshot', 'offset', 'scratch', 'transfer')) -> Dict[str, object]:
    from ..gnn.dataset import compute_normalization_stats
    from ..gnn.loss import PhysicsPINNLoss
    from ..gnn.trainer import train_gnn, train_gnn_transfer

    model_src, ns_src, cfg, lam = src
    dev = torch.device(N.DEVICE)
    out = {}
    zs = GNNPredictor(model_src, ns_src, k_neighbors=cfg['k'])
    out['zeroshot'] = zs
    fit = part(df, split['train'] + split['val'])
    out['offset'] = OffsetPredictor(zs, (target_matrix_ln(fit) - zs.predict_frame(fit)).mean(0))

    tr, (trl, val, _) = _gnn_loaders(df, split, cfg['k'])

    if 'scratch' in methods:
        # Scratch: India statistics, NGA hyper-parameters
        N.seed_all()
        ns = compute_normalization_stats(tr)
        m = N.gnn_build(cfg, ns)
        phys = PhysicsPINNLoss(ns['y_mean'], ns['y_std'], ns['e_mean'], ns['y_pga_mean'], ns['y_pga_std'], PSA_COLS)
        train_gnn(m, trl, val, ns, epochs=400, lr=cfg['lr'], weight_decay=cfg['weight_decay'], patience=40,
                  verbose=False, device=dev)
        train_gnn(m, trl, val, ns, epochs=150, lr=cfg['lr'] / 10, weight_decay=cfg['weight_decay'], patience=30,
                  physics_fn=phys, lambda_phys=lam, verbose=False, device=dev)
        out['scratch'] = GNNPredictor(m, ns, k_neighbors=cfg['k'])

    # Transfer: NGA weights and NGA statistics
    N.seed_all()
    phys_t = PhysicsPINNLoss(ns_src['y_mean'], ns_src['y_std'], ns_src['e_mean'], ns_src['y_pga_mean'],
                             ns_src['y_pga_std'], PSA_COLS)
    mt = train_gnn_transfer(model_src, trl, val, ns_src, phys_t, lambda_phys=lam, head_epochs=200,
                            full_epochs=150, head_lr=1e-3, backbone_lr=5e-5, full_head_lr=2e-4,
                            patience=30, device=dev)
    out['transfer'] = GNNPredictor(mt, ns_src, k_neighbors=cfg['k'])
    return out


# ---------------------------------------------------------------------------
# Cross-validation driver
# ---------------------------------------------------------------------------
def run_cv(family: str, df, folds) -> pd.DataFrame:
    src = load_source_tabnet() if family == 'tabnet' else load_source_gnn()
    builder = tabnet_methods if family == 'tabnet' else gnn_methods
    y_true = target_matrix_ln(df)
    oof: Dict[str, np.ndarray] = {}
    fold_rows, audits = [], {}
    t0 = time.time()
    for k in range(len(folds)):
        split = fold_partition(folds, k, seed=N.SEED)
        test = df['EQID'].isin(split['test']).to_numpy()
        methods = builder(df, split, src)
        for name, pred in methods.items():
            oof.setdefault(name, np.full_like(y_true, np.nan))
            oof[name][test] = pred.predict_frame(df[test].reset_index(drop=True))
            s = score_predictions(y_true[test], oof[name][test], df.loc[test, 'EQID'].to_numpy(), PSA_COLS)
            fold_rows.append({'family': family, 'method': name, 'fold': k,
                              **{m: s[m] for m in ['psa_rmse_ln', 'psa_r2_per_period', 'psa_r2_pooled',
                                                   'pga_rmse_ln', 'pga_r2', 'psa_bias_ln']}})
            if name in ('scratch', 'transfer'):
                audits.setdefault(name, []).append(physics_compliance(pred.scenario, T_S))
        print(f"[{family}] fold {k + 1}/{len(folds)} done ({time.time() - t0:.0f}s): " +
              ", ".join(f"{r['method']} R2pp={r['psa_r2_per_period']:.3f}" for r in fold_rows[-len(methods):]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(OUT_DIR / f'{family}_cv_folds.csv', index=False)
    rows = []
    for name, pred in oof.items():
        s = score_predictions(y_true, pred, df['EQID'].to_numpy(), PSA_COLS)
        s['per_output'].to_csv(OUT_DIR / f'{family}_{name}_per_output.csv', index=False)
        fr = folds_df[folds_df['method'] == name]
        row = {'family': family, 'method': name, **{k: v for k, v in s.items() if k != 'per_output'},
               'fold_psa_rmse_ln_sd': float(fr['psa_rmse_ln'].std()),
               'fold_psa_r2_per_period_sd': float(fr['psa_r2_per_period'].std())}
        if name in audits:
            mean_aud = pd.concat(audits[name]).groupby('rule', sort=False)['pass_rate'].mean().reset_index()
            mean_aud.to_csv(OUT_DIR / f'{family}_{name}_physics_audit.csv', index=False)
            row['physics_mean_pass'] = float(mean_aud['pass_rate'].mean())
            row['physics_min_pass'] = float(mean_aud['pass_rate'].min())
        rows.append(row)
        np.save(OUT_DIR / f'{family}_{name}_oof_pred_ln.npy', pred)
    np.save(OUT_DIR / 'oof_true_ln.npy', y_true)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / f'{family}_cv_summary.csv', index=False)
    print(summary[['method', 'psa_rmse_ln', 'psa_r2_per_period', 'psa_r2_pooled', 'pga_r2',
                   'psa_bias_ln']].round(4).to_string(index=False))
    return summary


def train_final(family: str, df) -> Dict:
    """Deployable regional model on all Indian events (85/15 event split for early stopping)."""
    if FINAL_SPLIT_PATH.exists():
        split = load_split(FINAL_SPLIT_PATH)
    else:
        split = make_event_split(df['EQID'], train_ratio=0.85, val_ratio=0.15, seed=N.SEED)
        split['val'] = split['val'] + split['test']
        split['test'] = []
        save_split(split, str(FINAL_SPLIT_PATH))
    split_t = {**split, 'test': split['val']}       # test unused; keeps builders' interface
    if family == 'tabnet':
        from ..tabnet.model import save_tabnet_bundle
        src = load_source_tabnet()
        pred = tabnet_methods(df, split_t, src, methods=('transfer',))['transfer']
        save_tabnet_bundle(pred.model, {'x_mean': src[1].mean_.astype(np.float32), 'x_std': src[1].scale_.astype(np.float32),
                                        'y_mean': src[2].mean_.astype(np.float32), 'y_std': src[2].scale_.astype(np.float32)},
                           N.MODELS_DIR, 'tabnet_him')
    else:
        from ..gnn.model import save_gnn_checkpoint
        src = load_source_gnn()
        pred = gnn_methods(df, split_t, src, methods=('transfer',))['transfer']
        save_gnn_checkpoint(str(N.MODELS_DIR / 'gnn_him.pt'), pred.model, pred.norm_stats, PSA_COLS,
                            extra={'cfg': src[2], 'lambda_phys': src[3], 'source': 'gnn_nga.pt'})
    aud = physics_compliance(pred.scenario, T_S)
    aud.to_csv(OUT_DIR / f'{family}_final_physics_audit.csv', index=False)
    return compliance_summary(aud)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['tabnet', 'gnn', 'all'], default='all')
    ap.add_argument('--skip-final', action='store_true')
    args = ap.parse_args()
    df, folds = load_data()
    print(f"India_ResP: {len(df)} records, {df['EQID'].nunique()} events, {len(folds)} folds "
          f"({[len(f) for f in folds]} events)")
    for fam in (['tabnet', 'gnn'] if args.model == 'all' else [args.model]):
        run_cv(fam, df, folds)
        if not args.skip_final:
            print(f"[{fam}] final model physics:", train_final(fam, df))


if __name__ == '__main__':
    main()
