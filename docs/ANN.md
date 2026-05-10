# Multi-Output Artificial Neural Network (ANN)

This project implements a standalone, fully-connected Artificial Neural Network (ANN) optimized for predicting full ground motion response spectra using the NGA-West2 dataset.

## Model Architecture
The model is a PyTorch-based Multi-Layer Perceptron (MLP) with the following structure:
- **Input Layer**: 6 features (Magnitude, Distance, Mechanism, NEHRP Class, log10 Vs30, log10 Rjb).
- **Hidden Layers**: 3 layers with [512, 256, 128] neurons respectively.
- **Activation**: ReLU throughout hidden layers.
- **Regularization**: Dropout (0.1) for better generalization.
- **Output Layer**: 92 targets (log10 PGA, log10 PGV, and 90 log10 Spectral Acceleration periods).

## Workflow Features
The training script `src/ann.py` supports a flexible lifecycle:
- **Training**: Uses AdamW optimizer with a `ReduceLROnPlateau` scheduler.
- **Early Stopping**: Monitored on validation loss with a patience of 30 epochs.
- **Model Checkpointing**: Saves the best state dictionary and optimizer state to `results/models/ann/ann_model.pt`.
- **Modes**:
    - **Evaluation (Default)**: Loads existing model and runs test metrics.
    - **Continuation**: Set `CONTINUE_TRAINING = True` to resume training from a checkpoint.
    - **Retrain**: Set `FORCE_RETRAIN = True` to start training from scratch.

## Results
- **Metrics**: Standard physical metrics (R2, MAE, RMSE, MAPE) are calculated in the log10 domain.
- **Plots**: Visualizations are generated using the Universal Plotting Suite in `plotting/`.
