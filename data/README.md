# Data Directory Structure and Policy

## Directory Layout
- `data/raw/`: Immutable raw files downloaded from external data providers (Parquet/CSV). Manifest file `manifest.json` tracks cryptographic hashes (SHA-256), timestamps, and source details. NEVER manually alter files in this directory.
- `data/interim/`: Aligned, validated, and normalized data. Missing values handled according to project policy (returns never forward-filled; secondary levels forward-filled up to 3 days with staleness flags).
- `data/processed/`: Final feature matrices and targets partitioned into train, validation, and test splits.
