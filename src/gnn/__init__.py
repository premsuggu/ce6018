"""
Seismic Graph Neural Network (GNN) for earthquake ground motion prediction.
Lazy attribute loading keeps data / metric utilities importable without eagerly
importing torch_geometric model code.
"""

_DATASET = ["PSA_COLS", "FULL_NGA_PSA_COLS", "NUM_PERIODS", "NODE_FEATURES", "EDGE_FEATURES",
            "get_intersection_periods", "clean_nga_flatfile", "clean_india_resp", "build_graphs",
            "build_seismic_graphs", "build_india_graphs", "split_graphs_by_events", "split_seismic_graphs",
            "compute_normalization_stats", "create_dataloaders", "CLASS_MEAN_VS30"]
_MODEL = ["SeismicGNN", "SeismicGNN_3Layer", "load_seismic_gnn", "save_gnn_checkpoint"]
_LOSS = ["DualMSELoss", "PhysicsPINNLoss", "AnchorLoss", "gnn_scenario_fn"]
_TRAINER = ["EarlyStopping", "train_gnn", "finetune_pinn", "train_gnn_transfer"]
_METRICS = ["predict_gnn", "evaluate_gnn", "compute_residuals", "decompose_sigma", "per_period_metrics"]

__all__ = _DATASET + _MODEL + _LOSS + _TRAINER + _METRICS


def __getattr__(name: str):
    for mod, names in [("dataset", _DATASET), ("model", _MODEL), ("loss", _LOSS),
                       ("trainer", _TRAINER), ("metrics", _METRICS)]:
        if name in names:
            import importlib
            return getattr(importlib.import_module(f".{mod}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
