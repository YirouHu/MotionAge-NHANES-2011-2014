# Data Reports

Use this folder for report generators whose main subject is a dataset, schema, or feature bundle.

Current canonical entrypoint:

- `scripts/reports/data/nhanes_covariate_eda.py`
- `scripts/reports/data/nhanes_mortality_l1_table.py`

Example:

```bash
python scripts/reports/data/nhanes_covariate_eda.py
python scripts/reports/data/nhanes_mortality_l1_table.py
python scripts/reports/data/nhanes_mortality_l1_table.py \
  --participant-ids-path data/processed/activity_mortstat/activity_mortstat_participant_summary.csv
```
