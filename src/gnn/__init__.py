"""
Seismic Graph Neural Network (GNN) module for earthquake ground motion prediction.
Supports lazy loading so pure data/metric utilities can be imported without eager PyG dependencies.
"""

__all__ = [
    "PSA_COLS",
    "FULL_NGA_PSA_COLS",
    "NUM_PERIODS",
    "get_intersection_periods",
    "clean_nga_flatfile",
    "clean_india_resp",
    "build_seismic_graphs",
    "build_india_graphs",
    "split_seismic_graphs",
    "compute_normalization_stats",
    "create_dataloaders",
    "SeismicGNN",
    "SeismicGNN_3Layer",
    "load_seismic_gnn",
    "DualMSELoss",
    "PhysicsPINNLoss",
    "AnchorLoss",
    "EarlyStopping",
    "train_gnn",
    "finetune_pinn",
    "evaluate_gnn",
    "compute_residuals",
    "decompose_sigma",
    "per_period_metrics",
]


def __getattr__(name: str):
    if name in [
        "PSA_COLS", "FULL_NGA_PSA_COLS", "NUM_PERIODS", "get_intersection_periods",
        "clean_nga_flatfile", "clean_india_resp", "build_seismic_graphs", "build_india_graphs",
        "split_seismic_graphs", "compute_normalization_stats", "create_dataloaders",
    ]:
        from . import dataset
        return getattr(dataset, name)
    elif name in ["SeismicGNN", "SeismicGNN_3Layer", "load_seismic_gnn"]:
        from . import model
        return getattr(model, name)
    elif name in ["DualMSELoss", "PhysicsPINNLoss", "AnchorLoss"]:
        from . import loss
        return getattr(loss, name)
    elif name in ["EarlyStopping", "train_gnn", "finetune_pinn"]:
        from . import trainer
        return getattr(trainer, name)
    elif name in ["evaluate_gnn", "compute_residuals", "decompose_sigma", "per_period_metrics"]:
        from . import metrics
        return getattr(metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
