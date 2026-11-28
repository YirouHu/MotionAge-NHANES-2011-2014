# Training Scripts

Use this folder for generic experiment execution entrypoints.

- `run_experiment.py`: single config-driven training run
- `run_tuning.py`: Optuna sweep using the same config family
- `run_winner_refit.py`: fixed-epoch train+val refit from a completed tuning run
