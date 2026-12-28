# CORAL

This repository contains the CORAL implementation, experiment profiles, aggregate results and the [test set of 124 electric vehicles](data/test/). CORAL processes operating data from vehicle, motor and energy storage tables. It supports recovery, forecasting and cell risk ranking.

## Quick start

Run the commands below from the repository root with Python 3.12. The six checks of the published results use only the Python standard library.

    python tests/test_results.py

Create a virtual environment for the CPU demo and experiments. For GPU experiments, install a CUDA-compatible build of PyTorch in that environment before installing the remaining dependencies.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip install --no-deps momentfm==0.1.4
    python run.py demo work/example
    python run.py --list

On Windows, activate with `.venv\Scripts\activate`. Installing MOMENT with `--no-deps` preserves the Transformers version required by Chronos. Some tree models require OpenMP on macOS.

The demo generates a synthetic workbook with three sheets and runs the CORAL preprocessing pipeline. Use a new output directory for each run. See [test set preprocessing](data/README.md#preprocessing) for instructions on processing the included workbooks.

## Code and results by paper section

| Paper section | Modules and inputs | Result files in `results/` (CSV) |
|---|---|---|
| §§3.2, 4.1 | `coral/preprocessing`, training-only scaling, qualification and scoring | — |
| §3.3 | `coral/model/physics_features.py` for causal physics, `coral_model.py` for history, fusion and task heads | paired, seeds |
| §3.4 | `coral/serving` for execution plans, shared computation and width-aware batching | consistency |
| §4.2 | `baselines`, `experiments/accuracy`, `experiments/ablation`, `experiments/extensibility` | paired, seeds, task_d, task_e |
| §4.3 | `experiments/robustness` | outages, stability |
| §4.4 | `experiments/generalization` | reindexing, configuration, coldstart, paired_coldstart |
| §4.5 | [Efficiency protocol](experiments/efficiency/README.md) | latency, stream_latency, consistency |
| §4.6 | `experiments/scalability` | burst, streaming |

The [results guide](results/README.md) describes the units and vehicle populations for each set of aggregate statistics.

Training and validation data, individual vehicle scores, training checkpoints and figure scripts are excluded.

## Licenses

- [Code](LICENSE) — You may copy, run and modify CORAL for non-commercial research, including peer review and reproduction of the paper’s results.
- [Data](DATA_LICENSE.md) — The [124-vehicle test set](data/README.md) is for non-commercial research only.

## Running experiments

Full training and GPU replay require authorized data and outputs from earlier stages. The paper reports GPU timings measured on an NVIDIA RTX 3070.

Use `python run.py MODULE --help` to check the inputs for each module. Use the same code version for training, evaluation and replay. The main model is defined in `coral/model/coral_model.py` and trained by `train_coral`. The upstream component encoder, task utilities and shared training dependencies are in `coral/encoder`, `coral/tasks` and `coral/support`.

1. Prepare the tables, register the vehicle split, fit scaling statistics and validate inputs. Use `statistical_baselines` for eligibility and `train_tasks` for the shared training inputs.
2. Run the upstream encoder stages for the parent model. The frozen encoder stage uses `refine_shared_encoder` and `evaluate_readouts`. The capacity control uses `train_expanded_encoder`, `evaluate_capacity_ac` and `evaluate_capacity_b`. The decay and gating stage uses `train_width_comparison` and `train_pair_batch32`. Keep the parent run directories and their metadata together.
3. Use `compare_abc` for the conventional baselines and `train_series` and `foundation_baselines validation` for the time-series models. Chronos and MOMENT start from random initialization. The seven reported time-series models use 2,000 steps. Table 2 of the paper lists all 16 baselines.
4. Use `evaluation_protocol freeze` to bind the split, normalizers, model files and validation references. Use `evaluation_protocol score`, `evaluate_series` and `foundation_baselines target` for the test set. Keep the completed evaluation directory for downstream evaluation.
5. Use the [experiment profiles](configs/paper.json) to reproduce the paper’s settings. The main run uses 2,000 training steps and seed 17. For the validation stability analysis, repeat training with seeds 29 and 43 in separate output directories.

The commands below assume that the encoder and evaluation outputs are available in `work/decay_gating` and `work/evaluation`, respectively. Append `--help` to any command to inspect its options.

    python run.py --profile train --seed17-dir work/decay_gating --output-dir work/coral
    python run.py --profile accuracy --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/accuracy
    python run.py --profile extensibility --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/new_tasks
    python run.py --profile robustness --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/robustness
    python run.py --profile generalization --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/generalization
    python run.py --profile efficiency --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/efficiency
    python run.py --profile scalability --coral-dir work/coral --evaluation-dir work/evaluation --output-dir work/scalability

## Tests

    python -m pytest -q tests
    python run.py test_train_capacity_control
    python run.py test_train_expanded_encoder
    python run.py test_a_budget --self-test

The last three commands run tests that pytest does not discover automatically. Two optional real-data checks in `test_evaluate_coral.py` use `CORAL_EVALUATION_RESULTS` or `data/evaluation_results`. They skip when those CSVs are absent. The remaining fixtures use temporary or synthetic inputs. Only load model artifacts you trust.
