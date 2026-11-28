# Transformer Mortality 60M Execution Plan

This document defines the execution plan for the `transformer` mortality experiments under the fixed-horizon label:

`Y = I(mortstat = 1 and permth_int <= 60)`

The goal is to mirror the successful GRU study structure while keeping the Transformer-specific decisions explicit.

## Locked Decisions

- Label definition stays fixed at `I(mortstat = 1 and permth_int <= 60)`.
- The Transformer family must use the exact same mortality study data as the GRU 60m family.
- Data preprocessing and static-covariate preprocessing must stay identical to the GRU 60m family so the comparison remains apples-to-apples.
- The first Transformer run is `Fitbit only` and is used to select the wearable backbone.
- Multimodal Transformer models will use a `separate static branch + fusion` design.
- Static covariates are not injected as time-varying inputs.
- After the Transformer-only winner is selected, the wearable backbone is frozen in config space for multimodal runs.
- Final refit remains a separate post-tuning stage backed by a shared module.

## Apples-to-Apples Comparability Rules

The core comparison goal is:

- same participants
- same labels
- same wearable windows
- same static covariates
- same preprocessing logic
- different model family only

This means the Transformer mortality study is not allowed to introduce a different data definition from the GRU mortality study.

### Shared Wearable Data Requirements

Transformer mortality configs must match the GRU 60m study on all of the following:

- use the same wearable source parquet as the GRU mortality family
- use the same `feature_columns`
- use the same `target_column`
- use the same `id_column`
- use the same `split.precomputed_dir = data/splits/gru_mortstat_seed42`
- use the same participant-level target mode
- use the same `min_attention_ratio`
- use the same train-stat intensity normalization logic
- use the same participant inclusion and exclusion rules implied by the existing data pipeline

Operational rule:

- if a Transformer config changes any of the above, it is no longer an apples-to-apples comparison against the GRU 60m family

### Shared Static Covariate Requirements

Transformer multimodal configs must use the same static covariate artifacts and preprocessing logic as the GRU 60m family.

For `age_only`:

- use the same `RIDAGEYR` source column
- use the same participant-level parquet source as the GRU mortality covariate family
- use the same missingness handling and standardization logic already implemented in the shared data pipeline

For `level1`:

- use the same level-1 mortality covariate artifact as the GRU 60m family
- `level1` includes `RIDAGEYR` by default
- use the same numeric and categorical column definitions as the GRU 60m family
- use the same categorical encoding, missing-indicator logic, and train-split-fitted preprocessing as the GRU 60m family

Operational rule:

- the Transformer branch may change the model architecture
- it may not change the covariate table definition or covariate preprocessing contract

### Shared Implementation Rule

To preserve apples-to-apples comparability:

- reuse the existing shared training data pipeline wherever possible
- do not create a Transformer-specific alternative data preparation path unless strictly necessary
- if a Transformer-specific implementation is required, it must reproduce the GRU data contract exactly
- any intentional divergence must be documented explicitly before running formal experiments

## Study Sequence

### Stage 1: Transformer + Fitbit Only

Purpose:

- establish the Transformer wearable backbone for the 60-month mortality task;
- produce the winner used to anchor all downstream multimodal Transformer configs.

Config family to create:

- `configs/experiments/transformer_mortstat/scratch_tuning_60m.yaml`

Expected output family:

- `experiments/transformer_mortstat_60m/scratch_tuning/*`

Search space to tune:

- `windowing.seq_len`: `[576, 1008]`
- `windowing.stride_ratio`: `[0.5, 1.0]`
- `model.d_model`: `[64, 128]`
- `model.nhead`: `[2, 4]`
- `model.num_layers`: `2..3`
- `model.dim_feedforward`: `[128, 256, 512]`
- `model.dropout`: `0.0 ~ 0.3`
- `model.hour_emb_dim`: `[4, 8, 16]`
- `model.day_emb_dim`: `[2, 4, 8]`
- `model.intensity_proj_dim`: `[8, 16, 32]`
- `training.batch_size`: `[32, 64]`
- `training.learning_rate`: `1e-4 ~ 1e-3` with log scale
- `training.weight_decay`: `1e-5 ~ 1e-3` with log scale

Fixed settings:

- `split.precomputed_dir = data/splits/gru_mortstat_seed42`
- `windowing.target_mode = participant`
- `windowing.min_attention_ratio = 0.3`
- wearable source parquet, participant filtering, and normalization logic must match the GRU 60m activity-only study
- `task.type = binary_classification`
- `task.selection_metric = auprc`
- `task.threshold_metric = balanced_accuracy`
- `labeling.followup_months = 60`

Not tuned in Stage 1:

- threshold
- refit epochs
- any static covariate settings

Winner definition:

- official winner is selected by validation AUPRC
- the selected winner also carries the validation-selected threshold

### Stage 2: Lock the Transformer Wearable Backbone

After Stage 1 completes:

- read the official Stage 1 winner;
- copy the winner backbone into the multimodal configs;
- do not continue searching Transformer backbone hyperparameters in the multimodal runs.

The anchored wearable backbone includes:

- `windowing.seq_len`
- `windowing.stride_ratio`
- `model.d_model`
- `model.nhead`
- `model.num_layers`
- `model.dim_feedforward`
- `model.dropout`
- `model.hour_emb_dim`
- `model.day_emb_dim`
- `model.intensity_proj_dim`

### Stage 3: Transformer + Age Only

Run two multimodal configs after the backbone is anchored:

- `Fitbit + age_only` late fusion
- `Fitbit + age_only` residual

Definition:

- `age_only = RIDAGEYR` only
- use the same age-only static covariate artifact definition as the GRU 60m family

Config families to create:

- `configs/experiments/transformer_mortstat_covariates/age_only_latefusion_scratch_60m.yaml`
- `configs/experiments/transformer_mortstat_covariates/age_only_residual_fusion_scratch_60m.yaml`

Expected output family:

- `experiments/transformer_mortstat_covariates_60m/core_v1/age_only_latefusion_scratch/*`
- `experiments/transformer_mortstat_covariates_60m/core_v1/age_only_residual_fusion_scratch/*`

### Stage 4: Transformer + Level-1 Covariates

Run two additional multimodal configs after the backbone is anchored:

- `Fitbit + L1` late fusion
- `Fitbit + L1` residual

Definition:

- `L1` includes `RIDAGEYR` by default
- operationally this means `RIDAGEYR + level-1 mortality covariates`
- use the same level-1 static covariate artifact definition as the GRU 60m family

Config families to create:

- `configs/experiments/transformer_mortstat_covariates/level1_latefusion_scratch_60m.yaml`
- `configs/experiments/transformer_mortstat_covariates/level1_residual_fusion_scratch_60m.yaml`

Expected output family:

- `experiments/transformer_mortstat_covariates_60m/core_v1/level1_latefusion_scratch/*`
- `experiments/transformer_mortstat_covariates_60m/core_v1/level1_residual_fusion_scratch/*`

## Multimodal Transformer Architecture

The multimodal Transformer should use the same high-level fusion philosophy as the GRU mortality study.

### Wearable Branch

- encode the Fitbit sequence with a Transformer encoder;
- pool the wearable sequence into a participant-level representation.

### Static Branch

- encode participant-level static covariates with a small MLP;
- inputs are:
  - `static_num`
  - `static_num_missing`
  - optional categorical embeddings

### Fusion Heads

Two prediction modes are required.

#### Late Fusion

- concatenate `wearable_repr` and `static_repr`;
- apply a fusion MLP;
- emit the final mortality logit.

#### Residual

- compute a base mortality logit from the wearable branch only;
- compute a static-conditioned delta logit from the fused representation;
- output `base_logit + delta_logit`.

## Multimodal Search Space

Once the Stage 1 Transformer backbone is locked, the multimodal runs should search only the static branch and fusion head.

Shared multimodal search space:

- `model.covariate_hidden_dim`: `[32, 64]`
- `model.covariate_output_dim`: `[16, 32]`
- `model.fusion_hidden_dim`: `[32, 64]`
- `model.fusion_dropout`: `0.0 ~ 0.2`
- `training.learning_rate`: `5e-4 ~ 2e-3` with log scale
- `training.weight_decay`: `1e-5 ~ 1e-3` with log scale

Shared multimodal fixed settings:

- `training.batch_size = 128` unless memory or device stability forces a reduction
- `prediction_mode = late_fusion` for late-fusion configs
- `prediction_mode = residual` and `zero_init_residual = true` for residual configs

## Final Refit Policy

Every official Transformer experiment in this family should support final refit.

Rules:

- keep `final_refit` as a top-level config block in the YAML;
- implement final refit through the shared winner-refit module;
- it is acceptable for `run_tuning.py` to invoke the shared winner-refit module after tuning finishes when `final_refit.run_after_tuning = true`;
- also keep `scripts/experiments/training/run_winner_refit.py` as a standalone entrypoint for rerunning the same winner hyperparameters on refreshed data;
- refit uses the selected winner hyperparameters;
- refit trains from scratch on `train + val`;
- refit runs for a fixed `18` epochs;
- refit reuses the threshold selected from the original tuning winner validation split.

Expected refit artifact location:

- `<tuning_run_dir>/winner_refit_trainval/`

## Naming and Provenance Rules

All Transformer mortality configs should make the horizon explicit.

Required conventions:

- config filenames should contain `60m`
- `experiment.name` should contain `60m`
- `experiment.output_dir` should contain `transformer_mortstat_60m` or `transformer_mortstat_covariates_60m`
- `tuning.study_name` should contain `60m`
- configs should include:
  - `labeling.followup_months: 60`
  - `labeling.target_definition: I(mortstat = 1 and permth_int <= 60)`

## Device Guidance

This repo already runs the GRU mortality family on CPU.

For Transformer, device choice should be treated as an explicit benchmark question:

- first run a small smoke comparison of `cpu` vs `mps`;
- if `mps` is stable and faster on this machine, it is acceptable to use it for the Transformer family;
- if `mps` causes instability or inconsistent behavior, fall back to `cpu`;
- do not mix device assumptions silently inside a formal comparison table.

## Recommended Execution Order

1. Implement `transformer_mortstat` activity-only config and run Stage 1 tuning.
2. Select the official Stage 1 winner by validation AUPRC.
3. Fill the winner Transformer backbone into the four multimodal configs.
4. Implement `transformer_covariates_binary`.
5. Run `age_only` late fusion and residual.
6. Run `level1` late fusion and residual.
7. Run final refit for each official winner.
8. Regenerate comparison reports only after all official winners and refits are complete.

## Deliverables Expected From This Plan

- one official `Transformer + Fitbit only` 60m winner
- one official `Transformer + age_only late fusion` 60m winner
- one official `Transformer + age_only residual` 60m winner
- one official `Transformer + level1 late fusion` 60m winner
- one official `Transformer + level1 residual` 60m winner
- optional refit artifacts for each official winner
- clean comparison tables against the GRU 60m family and the 60m baselines
