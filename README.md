# MotionAge: NHANES 2011-2014

This repository retrains the MotionAge GRU mortality models on NHANES 2011-2014 wrist accelerometry.
The 2003-2006 study used hip-worn ActiGraph activity counts (PAXRAW_C/D, `PAXINTEN`). NHANES
2011-2014 released wrist-worn minute-level MIMS (PAXMIN_G/H, `PAXMTSM`) instead, so the
wearable input is rebuilt from the CDC minute files. The models, search spaces, training settings,
split rules and the MotionAge analysis are the same as for 2003-2006.

The code base is the version of the 2003-2006 MotionAge code (package name `chronosense`) that was
used for the original analysis. The public repository [jackie-jiaqi-yin/MotionAge](https://github.com/jackie-jiaqi-yin/MotionAge)
contains a later, reorganized release of the same methods. Files under `src/` and the existing scripts are unchanged. The 2011-2014 work adds data-preparation
scripts, configs with the suffix `_1114`, and one script that runs the whole workflow.

## What Changes from 2003-2006

| Step | 2003-2006 | 2011-2014 |
| --- | --- | --- |
| Device | ActiGraph AM-7164, right hip | ActiGraph GT3X+, non-dominant wrist |
| Minute intensity | `PAXINTEN` activity counts (PAXRAW_C/D) | `PAXMTSM` MIMS units (PAXMIN_G/H) |
| Invalid minutes | `PAXSTAT` != 1 or `PAXCAL` != 1 | `PAXMTSM` < 0 or `PAXQFM` > 0 |
| Wear detection | Choi algorithm (90-min window, tolerance 2) | NHANES `PAXPREDM` in {1 wake wear, 2 sleep wear} |
| Days used | 7 recorded days | monitor days 2-8, aligned to clock time |
| 5-minute epoch | mean intensity over wear minutes; mask = share of wear minutes >= 0.2 | same |
| Mortality file | `data/raw/NHANES_total.csv` | `data/raw/NHANES_total_1114.csv` (public-use LMF 2019) |
| Feature file | `data/raw/NHANES_filtered_final.csv` | `data/raw/NHANES_1114.csv` |
| Household income | `INDHHINC` | `INDHHIN2`, codes 14 and 15 merged into 11 to match `INDHHINC` |
| Age | top-coded at 85 | top-coded at 80 |

Choi wear detection is not used because its zero-count rule is defined for activity counts and
does not carry over to MIMS. NHANES 2011-2014 has no hs-CRP (`LBXCRP`) and no `PAD020`, `PAD200`
or `PAD320`, so these columns are dropped.

## What Is Included

- `src/`: the MotionAge package (data pipeline, GRU models, training, tuning, MotionAge mapping), unchanged
- `scripts/data/nhanes1114/`: builds every 2011-2014 input from public NHANES files
- `scripts/experiments/nhanes1114/`: runs the full workflow and fills configs from tuning winners
- `configs/experiments/gru_mortstat/scratch_tuning_60m_1114.yaml`: activity-only GRU
- `configs/experiments/gru_mortstat_covariates/*_60m_1114.yaml`: the four covariate GRUs
- `configs/experiments/mortstat_cv/gru_primary_60m_1114.yaml`: 5-fold CV study
- `configs/analysis/motionage/winner_refit_binary_60m_no_clamp_1114.yaml`: MotionAge analysis template
- the 2003-2006 scripts, configs and tests, unchanged

## What Is Not Committed

- Raw NHANES files and the Linked Mortality Files
- Processed participant-level data (`data/`)
- Trained checkpoints, Optuna studies and experiment outputs (`experiments/`)

All inputs are public and are rebuilt with the commands below.

## Setup

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install numba requests    # only needed for prepare_mims_epochs.py
```

All commands are run from the repository root.

## Data

Download the following public files into `data/raw/nhanes1114/`.

| File | Source |
| --- | --- |
| `DEMO`, `PAXHD`, `PAXMIN` (`_G`, `_H`) | [NHANES 2011-2012](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2011), [NHANES 2013-2014](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2013). `prepare_mims_epochs.py` downloads these three if they are missing. PAXMIN is about 17 GB in total. |
| `GHB`, `TCHOL`, `TRIGLY`, `HDL`, `ALB_CR`, `BIOPRO`, `CBC`, `ALQ`, `SMQ`, `CDQ`, `DIQ`, `KIQ_U`, `MCQ`, `OSQ`, `BMX`, `BPX`, `DXX`, `DR1TOT`, `DR2TOT` (`_G`, `_H`) | same pages. `OSQ_G` does not exist. |
| `NHANES_2011_2012_MORT_2019_PUBLIC.dat`, `NHANES_2013_2014_MORT_2019_PUBLIC.dat` | [NCHS public-use Linked Mortality Files](https://www.cdc.gov/nchs/data-linkage/mortality-public.htm) |

## Reproduction

### 1. Build the inputs

```bash
python scripts/data/nhanes1114/prepare_mims_epochs.py
python scripts/data/nhanes1114/prepare_nhanes_total.py
python scripts/data/nhanes1114/prepare_nhanes_complete_case.py
```

| Script | Output |
| --- | --- |
| `prepare_mims_epochs.py` | `data/processed/nhanes1114_mims/cdc_page13_inputs.npz`: 5-minute MIMS epochs and wear mask, 7 days x 288 epochs, 14,156 participants aged 6 or older. QC tables and the weekly activity figure are written to `data/processed/nhanes1114_mims/qc/`. |
| `prepare_nhanes_total.py` | `data/raw/NHANES_total_1114.csv`: all 19,931 DEMO participants, 111 columns, same coding as `NHANES_total.csv` |
| `prepare_nhanes_complete_case.py` | `data/raw/NHANES_1114.csv`: complete-case feature table, 9,087 participants, 79 columns |

### 2. Train and evaluate

Run everything with one command:

```bash
python scripts/experiments/nhanes1114/run_all.py
```

Options:

- `--steps 2 3`: run only the listed steps
- `--device cuda`: train on a GPU
- `--followup-month-column permth_exm`: count follow-up from the MEC exam instead of the interview
- `--smoke`: tiny budget, to check that the workflow runs

Finished steps are skipped, so an interrupted run can be restarted with the same command. The
same workflow as individual commands is:

```bash
# Data preparation: activity parquet, covariates, mortality labels, train/val/test split, 5-fold split
python scripts/data/nhanes1114/run_data_pipeline.py

# Activity-only GRU: Optuna tuning (20 trials), then refit of the winner on train+val (18 epochs)
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru_mortstat/scratch_tuning_60m_1114.yaml

# Copy the activity-only winner backbone into the four covariate configs
python scripts/experiments/nhanes1114/finalize_configs.py backbone \
  --winner-config experiments/nhanes1114/gru_mortstat_60m/scratch_tuning/<run>/winner_refit_trainval/config.yaml

# Covariate GRUs: tune the covariate and fusion head with the backbone fixed
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru_mortstat_covariates/age_only_latefusion_scratch_60m_1114.yaml
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru_mortstat_covariates/age_only_residual_fusion_scratch_60m_1114.yaml
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru_mortstat_covariates/level1_latefusion_scratch_60m_1114.yaml
python scripts/experiments/training/run_tuning.py --config configs/experiments/gru_mortstat_covariates/level1_residual_fusion_scratch_60m_1114.yaml

# 5-fold CV and MotionAge
python scripts/experiments/nhanes1114/finalize_configs.py cv-study \
  --model gru_fitbit_only=experiments/nhanes1114/gru_mortstat_60m/scratch_tuning/<run> \
  --model gru_age_only_latefusion=experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1/age_only_latefusion_scratch/<run> \
  --model gru_age_only_residual=experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1/age_only_residual_fusion_scratch/<run> \
  --model gru_level1_latefusion=experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1/level1_latefusion_scratch/<run> \
  --model gru_level1_residual=experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1/level1_residual_fusion_scratch/<run>
python scripts/experiments/training/run_mortality_cv.py \
  --study-config configs/experiments/mortstat_cv/gru_primary_60m_1114.yaml \
  --fold-root data/splits/mortstat_1114_60m_cv_seed42
```

`<run>` is the timestamped tuning folder. `uv sync` installs the package, so `src` can be imported
from the repository root. Without it, add the repository root to `PYTHONPATH`. `run_all.py` and
`run_data_pipeline.py` set it automatically.

## Cohort and Splits

- Cohort: participants with MIMS epochs, eligible for mortality follow-up and present in
  `NHANES_1114.csv`: 8,283 participants with 369 deaths within 60 months
  (`I(mortstat = 1 and permth_int <= 60)`).
- Train/validation/test (60/20/20, stratified, seed 42): 4,969 / 1,657 / 1,657 participants,
  221 / 74 / 74 deaths.
- 5-fold CV: `data/splits/mortstat_1114_60m_cv_seed42`, seed 42.

Without the restriction to `NHANES_1114.csv` (`run_data_pipeline.py --keep-participants-without-features`),
the cohort is 10,024 participants and about 17% would have median-imputed covariates.

## Models

| Model ID | Config | Covariates | Fusion |
| --- | --- | --- | --- |
| `gru_fitbit_only` | `gru_mortstat/scratch_tuning_60m_1114.yaml` | none | none |
| `gru_age_only_latefusion` | `gru_mortstat_covariates/age_only_latefusion_scratch_60m_1114.yaml` | age | late fusion |
| `gru_age_only_residual` | `gru_mortstat_covariates/age_only_residual_fusion_scratch_60m_1114.yaml` | age | residual |
| `gru_level1_latefusion` | `gru_mortstat_covariates/level1_latefusion_scratch_60m_1114.yaml` | level 1 (7 variables) | late fusion |
| `gru_level1_residual` | `gru_mortstat_covariates/level1_residual_fusion_scratch_60m_1114.yaml` | level 1 (7 variables) | residual |

Age is `RIDAGEYR`. The level-1 variables are age, sex (`RIAGENDR`), household income (`INDHHINC`),
BMI, waist circumference, systolic and diastolic blood pressure.

Selected backbone for 2011-2014 (activity-only tuning, trial 3): `seq_len` 1008, `stride_ratio` 1.0,
`hidden_size` 64, `num_layers` 2, `dropout` 0.2209, `hour_emb_dim` 8, `day_emb_dim` 2. The four
covariate configs already contain these values. `configs/experiments/mortstat_cv/gru_primary_60m_1114.yaml`
lists the tuning runs used for the reported results. Both files are rewritten by
`finalize_configs.py` when the workflow is rerun.

## Outputs

| Path | Content |
| --- | --- |
| `experiments/nhanes1114/gru_mortstat_60m/scratch_tuning/<run>/` | activity-only tuning and `winner_refit_trainval/` |
| `experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1/<model>/<run>/` | covariate model tuning and refit |
| `experiments/mortality_cv_60m/mortality_cv_gru_primary_60m_1114/<model>/fold_k/` | per-fold refit, MotionAge mapping and test metrics |

## License

Released under the MIT License of the original MotionAge code. See [LICENSE](LICENSE).
