# Experiment Reports

Use this folder for report generators tied to a specific model family, run, or tuning study.

Current canonical entrypoints:

- `scripts/reports/experiments/gru_anchor_a_full_report.py`
- `scripts/reports/experiments/gru_covariates_core_v1_report.py`
- `scripts/reports/experiments/gru_tuning_best_trial_report.py`
- `scripts/reports/experiments/lstm_tuning_best_trial_report.py`
- `scripts/reports/experiments/transformer_best576_model_summary_report.py`
- `scripts/reports/experiments/watch_lstm_tuning_then_report.sh`

Examples:

```bash
python scripts/reports/experiments/gru_tuning_best_trial_report.py --tuning-dir experiments/gru_age/tuning
python scripts/reports/experiments/transformer_best576_model_summary_report.py --tuning-dir experiments/transformer_age/transformer_finetune_mps_v1_202603090229 --final-run-dir experiments/transformer_age/transformer_best576_final_202603101922
```
