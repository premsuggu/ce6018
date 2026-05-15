# Unified Data Loader

The framework utilizes a metadata-driven loading system designed to make models completely dataset-agnostic.

## Key Features
- **Registry-Based**: New datasets are added by defining a mapping in DATASET_REGISTRY within src/data_loader.py.
- **Format Support**: Natively supports .xlsx, .csv, and .mat (MATLAB).
- **Automated Preprocessing**:
  - Handles log10 transformations for distance, Vs30, and spectral acceleration.
  - Automatically identifies and sorts spectral periods.
  - Standardizes categorical features like Mechanism and Soil Classes.

## Unified Schema
Regardless of the source, models see these standard internal names:
- **Features**: mag, log10_dist, log10_vs30, mech, depth.
- **Targets**: log10_pga, log10_pgv, log10_sa_{period}.

## Dynamic I/O
The loader returns a dictionary containing dimensions (input_dim, output_dim) and period lists. Training scripts use these to initialize models:
`python
data = load_dataset('esm')
model = ANNRegressor(data['input_dim'], data['output_dim'], ...)
`

## Adding a Dataset
To add a new dataset:
1. Place the file in dataset/.
2. Add an entry to DATASET_REGISTRY mapping your raw column names to the unified schema.
3. The UnifiedDataLoader will handle the rest.
