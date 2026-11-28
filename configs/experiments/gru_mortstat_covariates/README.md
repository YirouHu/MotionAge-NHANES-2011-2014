# GRU Mortality Covariates Configs

This directory contains multimodal GRU configs for `mortstat` with participant-level NHANES covariates.

Current files:

- `level1_latefusion_scratch.yaml`
  - level-1 static covariates
  - late fusion
  - scratch training
  - uses the same split, windowing, and wearable backbone shape as the completed wearable-only `gru_mortstat` winner
- `level1_latefusion_scratch_60m.yaml`
  - same model/search space as `level1_latefusion_scratch.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
  - records the fixed-horizon label definition `I(mortstat = 1 and permth_int <= 60)`
- `level1_residual_fusion_scratch.yaml`
  - level-1 static covariates
  - residual logit fusion
  - scratch training
  - uses the same split, windowing, and wearable backbone shape as the completed wearable-only `gru_mortstat` winner
- `level1_residual_fusion_scratch_60m.yaml`
  - same model/search space as `level1_residual_fusion_scratch.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
  - records the fixed-horizon label definition `I(mortstat = 1 and permth_int <= 60)`
- `level2_latefusion_scratch_60m.yaml`
  - same wearable backbone and late-fusion search space as `level1_latefusion_scratch_60m.yaml`
  - `L2` in this naming scheme means the union of level-1 and level-2 mortality covariates
  - static branch uses `metadata_l12.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
- `level2_residual_fusion_scratch_60m.yaml`
  - same wearable backbone and residual-fusion search space as `level1_residual_fusion_scratch_60m.yaml`
  - `L2` in this naming scheme means the union of level-1 and level-2 mortality covariates
  - static branch uses `metadata_l12.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
- `level3_latefusion_scratch_60m.yaml`
  - same wearable backbone and late-fusion search space as `level1_latefusion_scratch_60m.yaml`
  - `L3` in this naming scheme means the full union of level-1, level-2, and level-3 mortality covariates
  - static branch uses `metadata_l123.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
- `level3_residual_fusion_scratch_60m.yaml`
  - same wearable backbone and residual-fusion search space as `level1_residual_fusion_scratch_60m.yaml`
  - `L3` in this naming scheme means the full union of level-1, level-2, and level-3 mortality covariates
  - static branch uses `metadata_l123.yaml`
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
- `age_only_latefusion_scratch_60m.yaml`
  - same wearable backbone and fusion search space as `level1_latefusion_scratch_60m.yaml`
  - static branch is restricted to `RIDAGEYR` only
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`
- `age_only_residual_fusion_scratch_60m.yaml`
  - same wearable backbone and fusion search space as `level1_residual_fusion_scratch_60m.yaml`
  - static branch is restricted to `RIDAGEYR` only
  - writes reruns into `experiments/gru_mortstat_covariates_60m/*`

Notes:

- all runs in this family should reuse `data/splits/gru_mortstat_seed42`
- the first multimodal round should stay aligned to `experiments/gru_mortstat/scratch_tuning/formal_tuning_202603300128`
- device is pinned to CPU for consistency with the wearable-only branch

For the 60-month rerun family, use the `*_60m.yaml` configs so the new outputs stay isolated from the legacy mortality results.
