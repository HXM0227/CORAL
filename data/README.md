# Input data

## Data availability

The [CORAL test set](test/) contains operating data from 124 electric vehicles in Guangzhou, China, collected in March 2025. Each vehicle has one Excel workbook with three sheets covering vehicle, drive motor and energy storage records.

The test set is for [non-commercial research only](../DATA_LICENSE.md). Access to the full 1,000-vehicle dataset, training and validation records, and vehicle-level split manifests remains restricted.

## Preprocessing

Run the following commands from the repository root to prepare and verify the 124 workbooks in `data/test/`. The reader recognizes the original Chinese sheet names through the [input aliases](../coral/preprocessing/input_aliases.py). Preserve the units, component order and timestamps.

    python run.py preprocess prepare --input-dir data/test --input-format xlsx --excel-layout vehicle-sheets --output-dir work/test
    python run.py preprocess verify --data-dir work/test

For a small synthetic example, run `python run.py demo work/example` and inspect `work/example/input`. The demo covers parsing and window generation only.

## Full training workflow

The full workflow below requires the complete input data in `data/raw/` and the original split in `data/split.json`. Fit normalization parameters on training vehicles only. Never fit them on the test set.

    python run.py preprocess prepare --input-dir data/raw --input-format xlsx --excel-layout vehicle-sheets --output-dir work/prepared
    python run.py preprocess verify --data-dir work/prepared
    python run.py preprocess fit --data-dir work/prepared --split-file data/split.json --output-dir work/scalers
    python run.py preprocess validate-inputs --help

Use a registered split consistent with the prepared inventory. The paper uses 374 training, 125 validation and 124 test vehicles. Task eligibility varies by vehicle. The split keys `source`, `validation` and `target` denote these three populations. The grid interval is 10 seconds, with forward fill limited to 20 seconds and a 300-second history and forecast horizon.
