# TabNet Transfer Learning Project

This project implements a multi-target TabNet architecture for ground motion prediction, featuring transfer learning from the global NGA-West2 database to a regional Himalayan dataset.

## Models
- **Source Model**: Trained on the full 92-output NGA-West2 domain to build robust physical representations.
- **Transfer Model**: Fine-tuned on the 27-output Himalayan dataset using the pretrained NGA-West2 foundation.
- **Truncated Model**: The starting point for transfer learning, where the final linear layer is truncated to the common subset of 27 targets.

## Model Visualization
For architectural inspection, models have been exported to ONNX format and are located in the `others/` directory:
- `others/source_model.onnx`
- `others/transfer_model.onnx`
- `others/truncated_model.onnx`

These can be opened using [Netron](https://netron.app/).

## Results
- **Checkpoints**: Saved in `results/tabnet-himalaya2/` as `.zip` files.
- **Tables**: Comprehensive metrics and sigma decomposition statistics are in `results/tabnet-himalaya2/tables/`.
- **Plots**: Visualization outputs are organized in the `plots/` subdirectories.
