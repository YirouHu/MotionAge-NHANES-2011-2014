# GRU Covariates Configs

This directory contains the current single-run configs for GRU models with static NHANES covariates.

## Current files

- `level1_residual_fusion_warmstart.yaml`
  - canonical formal config for the main level-1 residual-fusion experiment
  - uses warm-start from `experiments/gru_age/tuning/trial_15/checkpoints/best_model.pt`
  - automatically inherits `windowing` and wearable-branch structure keys from the anchor config

- `level1_residual_fusion_scratch.yaml`
  - level-1 residual-fusion run from scratch
  - no checkpoint initialization
  - inlines the wearable/windowing values that match the anchor setup

- `finetune.yaml`
  - backward-compatibility alias for the older level-1 warm-start naming
  - functionally the same experiment family as `level1_residual_fusion_warmstart.yaml`
  - keep using the clearer `level1_residual_fusion_warmstart.yaml` for new formal runs

## Recommended usage

For new formal runs, use:

```bash
python scripts/experiments/training/run_experiment.py \
  --config configs/experiments/gru_covariates/level1_residual_fusion_warmstart.yaml \
  --run-name seed42
```

For the scratch baseline, use:

```bash
python scripts/experiments/training/run_experiment.py \
  --config configs/experiments/gru_covariates/level1_residual_fusion_scratch.yaml \
  --run-name seed42
```

## Config design notes

- `level1_residual_fusion_warmstart.yaml` only keeps covariate/fusion/training choices explicit.
- The following keys are inherited from the warm-start anchor via `experiment.inherit_from_anchor`:
  - `windowing`
  - `model.hidden_size`
  - `model.num_layers`
  - `model.dropout`
  - `model.hour_emb_dim`
  - `model.day_emb_dim`
- If one of those inherited keys is manually set to a conflicting value, config loading will fail early instead of silently doing a partial warm-start.

## Outputs

The canonical warm-start config writes runs under:

```text
experiments/gru_covariates/core_v1/level1_residual_fusion_warmstart/
```

The canonical scratch config writes runs under:

```text
experiments/gru_covariates/core_v1/level1_residual_fusion_scratch/
```

## Reporting

For a completed single run, generate the self-contained HTML report with:

```bash
python scripts/reports/experiments/gru_covariates_run_report.py \
  --run-dir experiments/gru_covariates/core_v1/level1_residual_fusion_warmstart/<run_name>
```
