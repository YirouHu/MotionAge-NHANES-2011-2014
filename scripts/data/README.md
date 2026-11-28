# Data Scripts

Canonical entrypoints for data-related workflows:

- `fitbit_preprocessing.py`: build processed Fitbit artifacts
- `mortstat/prepare_activity_mortstat_joined.py`: one-time join of wearable activity rows with fixed-horizon mortality labels derived from `mortstat` and `permth_int`
- `mortstat/prepare_nhanes_mortality_covariates.py`: build mortality-ready NHANES covariate artifacts using a configurable horizon definition `I(mortstat = 1 and permth_int <= x_months)`
- `mortstat/prepare_nhanes_mortality_all_features_csv.py`: export one full participant-level CSV with all L1/L2/L3 NHANES features plus `RIDAGEYR` and the derived fixed-horizon mortality label

Use this folder for future data-prep and schema-oriented commands.
