"""
NGA-West2 pipeline: identical protocol for TabNet and the GNN.

Steps (docs/comparison/protocol.md):
  1. Shared cleaned data (src/common/data.py) + shared event split
     (results/splits/nga_split.json, 70/15/15 by EQID, seed 42).
  2. Hyper-parameter search with Optuna (same number of trials per model), objective =
     validation data loss of stage 1 (no physics).
  3. Stage 1 with the best hyper-parameters, then stage 2 (physics, randomised probes, up to
     STAGE2_EPOCHS with patience STAGE2_PATIENCE) for each lambda in a grid; lambda is chosen as the lowest validation ln-RMSE among candidates whose
     every physics rule passes >= PASS_THRESHOLD on the dense audit grid.
  4. Test-set scoring (src/evaluation) and physics audit; artifacts written to
     results/models/v2/ and results/comparison/nga/.

Usage:
    python -m src.pipelines.nga --model all --trials 20
"""

import argparse
import copy
import json
import pickle
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from ..common.data import NGA_PATH, load_nga, target_matrix_ln
from ..common.features import PSA_COLS, period_seconds
from ..common.splits import load_split, make_event_split, save_split
from ..evaluation import compliance_summary, physics_compliance, score_predictions
from .predictors import GNNPredictor, TabNetPredictor

RESULTS = Path('results')
SPLIT_PATH = RESULTS / 'splits' / 'nga_split.json'
CACHE_PATH = RESULTS / 'cache' / 'nga_clean.pkl'
MODELS_DIR = RESULTS / 'models' / 'v2'
OUT_DIR = RESULTS / 'comparison' / 'nga'
TUNE_DIR = RESULTS / 'tuning'
LAMBDA_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
STAGE2_EPOCHS, STAGE2_PATIENCE = 150, 30
PASS_THRESHOLD = 0.98
SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
T_S = period_seconds(PSA_COLS)


def seed_all(seed: int = SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data() -> Tuple[pd.DataFrame, Dict]:
    """Cleaned NGA frame (cached) and the shared event split (created once)."""
    if CACHE_PATH.exists():
        df = pd.read_pickle(CACHE_PATH)
    else:
        df = load_nga(NGA_PATH)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(CACHE_PATH)
    if SPLIT_PATH.exists():
        split = load_split(SPLIT_PATH)
    else:
        split = make_event_split(df['EQID'], seed=SEED)
        save_split(split, str(SPLIT_PATH))
    return df, split


def part(df: pd.DataFrame, split: Dict, name: str) -> pd.DataFrame:
    return df[df['EQID'].isin(split[name])].reset_index(drop=True)


def val_rmse_ln(predictor, df_val: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((target_matrix_ln(df_val) - predictor.predict_frame(df_val)) ** 2)))


def audit(predictor, r_max: float = 300.0) -> pd.DataFrame:
    return physics_compliance(predictor.scenario, T_S, r_max=r_max)


def is_compliant(df_audit: pd.DataFrame) -> bool:
    return bool((df_audit['pass_rate'] >= PASS_THRESHOLD).all())


def choose_lambda(candidates):
    """candidates: list of dicts with 'lambda', 'val_rmse', 'audit'. Returns the chosen one."""
    ok = [c for c in candidates if is_compliant(c['audit'])]
    if ok:
        return min(ok, key=lambda c: c['val_rmse'])
    return max(candidates, key=lambda c: (c['audit']['pass_rate'].min(), -c['val_rmse']))


# ---------------------------------------------------------------------------
# TabNet
# ---------------------------------------------------------------------------
def tabnet_bundle(df, split, scaler_X=None, scaler_y=None):
    from ..tabnet.dataset import _add_tabnet_columns, bundle_from_split
    return bundle_from_split(_add_tabnet_columns(df, PSA_COLS), split, PSA_COLS, scaler_X, scaler_y)


def tabnet_stage1(bundle, cfg, epochs, patience, verbose=False):
    from ..tabnet.model import build_tabnet_regressor
    from ..tabnet.trainer import train_tabnet_staged
    seed_all()
    model = build_tabnet_regressor(cfg, input_dim=bundle.input_dim, output_dim=bundle.output_dim, device=DEVICE)
    model, hist = train_tabnet_staged(model, bundle, None, stage1_epochs=epochs, stage2_epochs=0,
                                      batch_size=cfg['batch_size'], stage1_lr=cfg['lr'], patience=patience,
                                      weight_decay=cfg.get('weight_decay', 1e-5), device=DEVICE, verbose=verbose)
    return model, hist


def tune_tabnet(bundle, n_trials: int) -> Dict:
    import optuna

    def objective(trial):
        nd = trial.suggest_categorical('n_d', [8, 16, 32, 64])
        cfg = {'n_d': nd, 'n_a': nd,
               'n_steps': trial.suggest_int('n_steps', 3, 7),
               'gamma': trial.suggest_float('gamma', 1.0, 2.0),
               'lambda_sparse': trial.suggest_float('lambda_sparse', 1e-6, 1e-3, log=True),
               'n_independent': trial.suggest_int('n_independent', 1, 3),
               'n_shared': trial.suggest_int('n_shared', 1, 3),
               'momentum': trial.suggest_float('momentum', 0.01, 0.4, log=True),
               'lr': trial.suggest_float('lr', 1e-3, 3e-2, log=True),
               'batch_size': trial.suggest_categorical('batch_size', [128, 256, 512]),
               'virtual_batch_size': trial.suggest_categorical('virtual_batch_size', [64, 128]),
               'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
               'seed': SEED}
        _, hist = tabnet_stage1(bundle, cfg, epochs=80, patience=12)
        return float(hist['val_data_loss'].min())

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({'n_a': best['n_d'], 'seed': SEED})
    _save_tuning('tabnet_nga', study, best)
    return best


def run_tabnet(df, split, n_trials: int, verbose=True, lambdas=None) -> Dict:
    from ..tabnet.loss import TabNetPhysicsLoss
    from ..tabnet.model import save_tabnet_bundle
    from ..tabnet.trainer import train_tabnet_staged

    bundle = tabnet_bundle(df, split)
    cfg = _load_tuning('tabnet_nga') or tune_tabnet(bundle, n_trials)
    t0 = time.time()
    model, hist1 = tabnet_stage1(bundle, cfg, epochs=250, patience=25, verbose=verbose)
    stage1_state = copy.deepcopy(model.network.state_dict())
    stats = bundle.get_scaler_stats()

    candidates = []
    for lam in (lambdas or LAMBDA_GRID):
        seed_all()
        model.network.load_state_dict(stage1_state)
        phys = TabNetPhysicsLoss(stats['x_mean'], stats['x_std'], stats['y_mean'], stats['y_std'], PSA_COLS)
        model, hist2 = train_tabnet_staged(model, bundle, phys, stage1_epochs=0, stage2_epochs=STAGE2_EPOCHS,
                                           batch_size=cfg['batch_size'], stage2_lr=cfg['lr'] / 10, lambda_phys=lam,
                                           patience=STAGE2_PATIENCE, weight_decay=cfg.get('weight_decay', 1e-5),
                                           device=DEVICE, verbose=False)
        pred = TabNetPredictor(model, bundle.scaler_X, bundle.scaler_y)
        c = {'lambda': lam, 'val_rmse': val_rmse_ln(pred, part(df, split, 'val')), 'audit': audit(pred),
             'state': copy.deepcopy(model.network.state_dict()), 'hist': hist2}
        candidates.append(c)
        if verbose:
            print(f"  lambda={lam:<5} val ln-RMSE={c['val_rmse']:.4f} min pass={c['audit']['pass_rate'].min():.3f}")
    best = choose_lambda(candidates)
    model.network.load_state_dict(best['state'])
    train_time = time.time() - t0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_tabnet_bundle(model, stats, MODELS_DIR, 'tabnet_nga')
    hist = pd.concat([hist1, best['hist'].assign(epoch=lambda d: d['epoch'] + len(hist1))], ignore_index=True)
    hist.to_csv(MODELS_DIR / 'tabnet_nga_history.csv', index=False)
    pred = TabNetPredictor(model, bundle.scaler_X, bundle.scaler_y)
    n_params = sum(p.numel() for p in model.network.parameters())
    return _finish('tabnet', pred, df, split, cfg, best, candidates, train_time, n_params)


# ---------------------------------------------------------------------------
# GNN
# ---------------------------------------------------------------------------
def gnn_data(df, split, k: int, batch_size: int):
    from ..gnn.dataset import _add_gnn_columns, build_graphs, compute_normalization_stats, \
        create_dataloaders, split_graphs_by_events
    graphs = build_graphs(_add_gnn_columns(df), periods=PSA_COLS, k=k)
    tr, va, te = split_graphs_by_events(graphs, split)
    ns = compute_normalization_stats(tr)
    return (tr, va, te), ns, create_dataloaders(tr, va, te, batch_size=batch_size)


def gnn_build(cfg, ns):
    from ..gnn.model import SeismicGNN
    return SeismicGNN(node_in=8, edge_dim=3, hidden1=cfg['hidden1'], hidden2=cfg['hidden2'],
                      num_outputs=len(PSA_COLS), x_mean=ns['x_mean'], x_std=ns['x_std'],
                      e_mean=ns['e_mean'], e_std=ns['e_std'], aggr_op='mean', act='silu')


def tune_gnn(df, split, n_trials: int) -> Dict:
    import optuna
    from ..gnn.trainer import train_gnn

    # NNConv materialises a (hidden1 x hidden2) weight matrix per edge, so memory scales with
    # hidden1 * hidden2 * edges-per-batch; the size pairs below fit a 4 GB GPU at batch <= 16.
    sizes = {'64x32': (64, 32), '128x32': (128, 32), '128x64': (128, 64), '256x32': (256, 32), '256x64': (256, 64)}

    def objective(trial):
        h1, h2 = sizes[trial.suggest_categorical('sizes', list(sizes))]
        cfg = {'hidden1': h1, 'hidden2': h2,
               'k': trial.suggest_categorical('k', [2, 4, 8]),
               'lr': trial.suggest_float('lr', 1e-3, 2e-2, log=True),
               'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
               'batch_size': trial.suggest_categorical('batch_size', [4, 8, 16])}
        seed_all()
        _, ns, (trl, val, _) = gnn_data(df, split, cfg['k'], cfg['batch_size'])
        model = gnn_build(cfg, ns)
        try:
            _, best_val, _ = train_gnn(model, trl, val, ns, epochs=150, lr=cfg['lr'],
                                       weight_decay=cfg['weight_decay'], patience=20, verbose=False,
                                       device=torch.device(DEVICE))
        except torch.cuda.OutOfMemoryError:
            del model
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()
        return best_val

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best['hidden1'], best['hidden2'] = sizes[best.pop('sizes')]
    _save_tuning('gnn_nga', study, best)
    return best


def run_gnn(df, split, n_trials: int, verbose=True, lambdas=None) -> Dict:
    from ..gnn.loss import PhysicsPINNLoss
    from ..gnn.model import save_gnn_checkpoint
    from ..gnn.trainer import train_gnn

    cfg = _load_tuning('gnn_nga') or tune_gnn(df, split, n_trials)
    dev = torch.device(DEVICE)
    seed_all()
    _, ns, (trl, val, _) = gnn_data(df, split, cfg['k'], cfg['batch_size'])
    t0 = time.time()
    model = gnn_build(cfg, ns)
    hist1, _, _ = train_gnn(model, trl, val, ns, epochs=400, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                            patience=40, verbose=verbose, device=dev)
    stage1_state = copy.deepcopy(model.state_dict())

    candidates = []
    for lam in (lambdas or LAMBDA_GRID):
        seed_all()
        model.load_state_dict(stage1_state)
        phys = PhysicsPINNLoss(ns['y_mean'], ns['y_std'], ns['e_mean'], ns['y_pga_mean'], ns['y_pga_std'], PSA_COLS)
        hist2, _, _ = train_gnn(model, trl, val, ns, epochs=STAGE2_EPOCHS, lr=cfg['lr'] / 10,
                                weight_decay=cfg['weight_decay'], patience=STAGE2_PATIENCE, physics_fn=phys,
                                lambda_phys=lam, verbose=False, device=dev)
        pred = GNNPredictor(model, ns, k_neighbors=cfg['k'])
        c = {'lambda': lam, 'val_rmse': val_rmse_ln(pred, part(df, split, 'val')), 'audit': audit(pred),
             'state': copy.deepcopy(model.state_dict()), 'hist': hist2}
        candidates.append(c)
        if verbose:
            print(f"  lambda={lam:<5} val ln-RMSE={c['val_rmse']:.4f} min pass={c['audit']['pass_rate'].min():.3f}")
    best = choose_lambda(candidates)
    model.load_state_dict(best['state'])
    train_time = time.time() - t0

    hist = {k: hist1[k] + best['hist'][k] for k in hist1}
    save_gnn_checkpoint(str(MODELS_DIR / 'gnn_nga.pt'), model, ns, PSA_COLS,
                        extra={'cfg': cfg, 'lambda_phys': best['lambda'], 'history': hist,
                               'stage1_epochs': len(hist1['train'])})
    pred = GNNPredictor(model, ns, k_neighbors=cfg['k'])
    n_params = sum(p.numel() for p in model.parameters())
    return _finish('gnn', pred, df, split, cfg, best, candidates, train_time, n_params)


# ---------------------------------------------------------------------------
# Shared reporting
# ---------------------------------------------------------------------------
def _finish(name, pred, df, split, cfg, best, candidates, train_time, n_params) -> Dict:
    df_test = part(df, split, 'test')
    y_true, y_pred = target_matrix_ln(df_test), pred.predict_frame(df_test)
    scores = score_predictions(y_true, y_pred, df_test['EQID'].to_numpy(), PSA_COLS)
    aud = audit(pred)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores['per_output'].to_csv(OUT_DIR / f'{name}_per_output.csv', index=False)
    aud.to_csv(OUT_DIR / f'{name}_physics_audit.csv', index=False)
    np.savez_compressed(OUT_DIR / f'{name}_test_predictions.npz', record_id=df_test['record_id'].to_numpy(),
                        eqid=df_test['EQID'].to_numpy(), y_true_ln=y_true, y_pred_ln=y_pred)
    summary = {k: v for k, v in scores.items() if k != 'per_output'}
    summary.update({'model': name, 'cfg': cfg, 'lambda_phys': best['lambda'], 'n_params': int(n_params),
                    'train_time_s': round(train_time, 1), 'physics': compliance_summary(aud),
                    'lambda_search': [{'lambda': c['lambda'], 'val_rmse_ln': c['val_rmse'],
                                       'min_pass_rate': float(c['audit']['pass_rate'].min()),
                                       'compliant': is_compliant(c['audit'])} for c in candidates]})
    with open(OUT_DIR / f'{name}_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"\n[{name}] test PSA ln-RMSE={summary['psa_rmse_ln']:.4f} | R2 per-period={summary['psa_r2_per_period']:.4f}"
          f" | PGA R2={summary['pga_r2']:.4f} | lambda={best['lambda']} | physics mean pass={summary['physics']['mean_pass_rate']:.4f}")
    return summary


def _save_tuning(name, study, best):
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(TUNE_DIR / f'{name}_trials.csv', index=False)
    with open(TUNE_DIR / f'{name}_best.json', 'w', encoding='utf-8') as f:
        json.dump({'best_params': best, 'best_value': study.best_value, 'n_trials': len(study.trials)}, f, indent=1)


def _load_tuning(name):
    p = TUNE_DIR / f'{name}_best.json'
    if p.exists():
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)['best_params']
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['tabnet', 'gnn', 'all'], default='all')
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--lambdas', type=float, nargs='+', default=None,
                    help='subset of the lambda grid to (re)run, e.g. after an interrupted search')
    args = ap.parse_args()
    df, split = load_data()
    print(f"NGA: {len(df)} records, {df['EQID'].nunique()} events | split events "
          f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    if args.model in ('tabnet', 'all'):
        run_tabnet(df, split, args.trials, lambdas=args.lambdas)
    if args.model in ('gnn', 'all'):
        run_gnn(df, split, args.trials, lambdas=args.lambdas)


if __name__ == '__main__':
    main()
