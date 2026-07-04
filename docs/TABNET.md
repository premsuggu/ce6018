# TabNet Transfer Learning Project

This project implements a multi-target TabNet architecture for ground motion prediction, featuring transfer learning from the global NGA-West2 database to a regional Himalayan dataset.

## Directory Structure
To maintain modularity, TabNet-specific logic is isolated in `src/tabnet/`:
- `src/tabnet/tabnet_core.py`: Shared TabNet helpers, custom loss functions, and transfer training loops.
- `src/tabnet/tabnet_src.py`: Training script for the 92-output NGA-West2 Source Model.
- `src/tabnet/tabnet_him.py`: Transfer learning script for the 27-output Himalayan Model.

## Architecture
- **Source Model**: Trained on the full NGA-West2 dataset to build robust physical representations.
- **Transfer Model**: Initialized via **In-Memory Truncation** of the Source Model's final layer and fine-tuned on Himalayan data.

## Workflow Features
The training scripts support a flexible lifecycle:
- **Evaluation (Default)**: Loads existing model and runs test metrics.
- **Continuation**: Set `CONTINUE_TRAINING_SOURCE = True` (or `_TRANSFER`) to resume training from a checkpoint.
- **Retrain**: Set `FORCE_RETRAIN_SOURCE = True` (or `_TRANSFER`) to start training from scratch.

## Results
- **Checkpoints**: Saved in `results/models/tabnet/` as `.zip` files.
- **Plots**: Generated using the Universal Plotting Suite in `plotting/`.
- **Physics-aware attenuation figure**: `python plotting/tabnet_src_physical.py --dataset both` reproduces the old source/Himalayan panels with monotone smoothing and non-crossing magnitude envelopes.
