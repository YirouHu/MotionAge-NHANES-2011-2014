# Experiment Scripts

Experiment scripts are grouped by role instead of staying flat in one folder.

Layout:

- `scripts/experiments/training/`: generic training, tuning, and winner refit entrypoints
- `scripts/experiments/baselines/`: covariate-only mortality baselines
- `scripts/experiments/motionage/`: second-stage MotionAge analysis and refit+analysis pipelines
- `scripts/experiments/comparison/`: cross-run summaries, seed sweeps, and comparison figures
- `scripts/experiments/age_regression/`: age-regression studies that are separate from mortality
- `scripts/experiments/_shared/`: shared helpers used by experiment entrypoints

Canonical entrypoints:

- `scripts/experiments/training/run_experiment.py`
- `scripts/experiments/training/run_tuning.py`
- `scripts/experiments/training/run_winner_refit.py`

Use the subfolder path in new commands and documentation.
