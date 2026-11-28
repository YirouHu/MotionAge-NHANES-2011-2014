# Experiment Configs

Experiment configs are now grouped by subject instead of kept flat in one directory.

Layout:

- `configs/experiments/gru/`
- `configs/experiments/gru_covariates/`
- `configs/experiments/lstm/`
- `configs/experiments/transformer/`

Rule:

- the directory tells you the model family or study subject;
- the filename tells you the concrete variant;
- study-level configs stay next to the subject they orchestrate.

Common entrypoints:

```bash
python scripts/experiments/training/run_experiment.py --config configs/experiments/gru/fitbit.yaml
python scripts/experiments/training/run_experiment.py --config configs/experiments/gru_covariates/finetune.yaml
python scripts/experiments/training/run_tuning.py --config configs/experiments/lstm/fitbit_finetune.yaml
```
