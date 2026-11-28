# Scripts Guide

Scripts are organized by subtopic. The preferred entrypoints now live in subfolders:

- `scripts/data/`: data preparation and schema tooling
- `scripts/experiments/`: training and tuning entrypoints
- `scripts/exploration/`: quick sanity checks and general EDA
- `scripts/reports/`: report generators grouped by subject

Use these subfolder paths in commands and documentation.

## Canonical Entry Points

### Data

- `scripts/data/fitbit_preprocessing.py`
- `scripts/data/prepare_nhanes_covariates.py`
- `scripts/data/recover_and_profile_nhanes_workbook.py`

Examples:

```bash
python scripts/data/fitbit_preprocessing.py --config configs/fitbit_preprocess.yaml
python scripts/data/prepare_nhanes_covariates.py
python scripts/data/recover_and_profile_nhanes_workbook.py
```

### Experiments

- `scripts/experiments/training/run_experiment.py`
- `scripts/experiments/training/run_tuning.py`

Examples:

```bash
python scripts/experiments/training/run_experiment.py --config configs/experiments/gru/fitbit.yaml
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru/fitbit.yaml
```

### Exploration

- `scripts/exploration/peek_downsample.py`
- `scripts/exploration/generate_report.py`
- `scripts/exploration/generate_hourly_agegroup_figures.py`
- `scripts/exploration/generate_motionage_accel_storyboard.py`

Examples:

```bash
python scripts/exploration/peek_downsample.py data/processed/.../fitbit_downsampled.parquet --show-head
python scripts/exploration/generate_report.py --output docs/custom_report.html
python scripts/exploration/generate_hourly_agegroup_figures.py
python scripts/exploration/generate_motionage_accel_storyboard.py \
  --fold-root experiments/mortality_cv_60m/mortality_cv_primary_60m/gru_level1_latefusion/fold_0/motionage_no_clamp
```

### Reports

- `scripts/reports/data/nhanes_covariate_eda.py`
- `scripts/reports/experiments/gru_tuning_best_trial_report.py`
- `scripts/reports/experiments/transformer_best576_model_summary_report.py`

## Notes

- Keep heavy logic in `src/`; scripts should stay as thin orchestration entrypoints.
- When adding a new script, choose the subtopic folder first.
