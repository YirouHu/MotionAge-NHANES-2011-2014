# GRU Mortstat Configs

- `scratch_tuning.yaml`: CPU scratch-training plus tuning config for the wearable-only binary `mortstat` path.
  Uses `n_jobs=3` with `torch_num_threads=4` and `torch_num_interop_threads=1` to avoid CPU oversubscription during Optuna tuning.
  The binary task now ranks checkpoints/trials by `task.selection_metric=auprc` and keeps threshold analysis separate via `task.threshold_metric=balanced_accuracy`.
- `warmstart.yaml`: CPU warm-start finetune template that should be initialized from the selected `gru_mortstat` scratch-tuning checkpoint, not from `gru_age`.
- `scratch_tuning_60m.yaml`: same training flow as `scratch_tuning.yaml`, but writes reruns into `experiments/gru_mortstat_60m/*` and records the fixed-horizon label definition `I(mortstat = 1 and permth_int <= 60)`.
- `warmstart_60m.yaml`: same warm-start flow as `warmstart.yaml`, but writes reruns into `experiments/gru_mortstat_60m/*` and is intended to warm-start from the selected `gru_mortstat_60m` scratch checkpoint.

Both configs write into `experiments/gru_mortstat/*` so the mortality runs stay separate from age and covariate experiments.
Use the `*_60m.yaml` variants for the fixed-horizon mortality rerun family so new results do not overwrite the legacy ever-died runs.
