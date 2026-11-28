"""Run the NHANES 2011-2014 GRU mortality workflow end to end.

Steps (finished steps are skipped, so an interrupted run can be restarted):
  0. check Python version, packages and input files
  1. data preparation: MIMS activity parquet, covariates, mortality labels, train/val/test split, 5-fold CV split
  2. activity-only GRU: Optuna tuning (20 trials) and winner refit on train+val
  3. copy the step-2 winner backbone into the four covariate configs
  4. four covariate GRUs: tuning (20 trials each) and winner refit
  5. write the CV study config and run 5-fold CV with MotionAge

Inputs (see README.md for how to build them):
  data/processed/nhanes1114_mims/cdc_page13_inputs.npz
  data/raw/NHANES_total_1114.csv
  data/raw/NHANES_1114.csv

Usage (from the repository root):
  python scripts/experiments/nhanes1114/run_all.py
  python scripts/experiments/nhanes1114/run_all.py --steps 2 3 --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

NPZ = ROOT / "data" / "processed" / "nhanes1114_mims" / "cdc_page13_inputs.npz"
TOTAL_CSV = ROOT / "data" / "raw" / "NHANES_total_1114.csv"
FEATURE_CSV = ROOT / "data" / "raw" / "NHANES_1114.csv"

FITBIT = ("gru_fitbit_only", "configs/experiments/gru_mortstat/scratch_tuning_60m_1114.yaml",
          "experiments/nhanes1114/gru_mortstat_60m/scratch_tuning")
COV_CFG = "configs/experiments/gru_mortstat_covariates"
COV_BASE = "experiments/nhanes1114/gru_mortstat_covariates_60m/core_v1"
COVARIATE_MODELS = [
    ("gru_age_only_latefusion", f"{COV_CFG}/age_only_latefusion_scratch_60m_1114.yaml",
     f"{COV_BASE}/age_only_latefusion_scratch"),
    ("gru_age_only_residual", f"{COV_CFG}/age_only_residual_fusion_scratch_60m_1114.yaml",
     f"{COV_BASE}/age_only_residual_fusion_scratch"),
    ("gru_level1_latefusion", f"{COV_CFG}/level1_latefusion_scratch_60m_1114.yaml",
     f"{COV_BASE}/level1_latefusion_scratch"),
    ("gru_level1_residual", f"{COV_CFG}/level1_residual_fusion_scratch_60m_1114.yaml",
     f"{COV_BASE}/level1_residual_fusion_scratch"),
]
CV_FOLD_ROOT = "data/splits/mortstat_1114_60m_cv_seed42"
CV_STUDY_CONFIG = "configs/experiments/mortstat_cv/gru_primary_60m_1114.yaml"
CV_STUDY_ROOT = ROOT / "experiments" / "mortality_cv_60m" / "mortality_cv_gru_primary_60m_1114"
REQUIRED_PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "yaml", "pyarrow", "torch", "optuna",
                     "matplotlib", "tqdm", "joblib"]

# Tiny budget for checking that the workflow runs; not for real results.
SMOKE_OVERRIDES = ["tuning.n_trials=2", "tuning.n_jobs=1", "training.max_epochs=2",
                   "training.limit_train_batches=3", "final_refit.epochs=1"]


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


def run(args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, *args]
    print(">>> " + " ".join(cmd), flush=True)
    start = time.time()
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode != 0:
        raise SystemExit(f"\n[failed] command returned {result.returncode}")
    print(f"[done] {(time.time() - start) / 60:.1f} min", flush=True)


def finished_run(output_dir: str, run_name: str) -> Path | None:
    """Latest tuning run that has winner_refit_trainval/config.yaml."""
    base = ROOT / output_dir
    if not base.exists():
        return None
    done = [p for p in base.iterdir()
            if p.is_dir() and p.name.startswith(f"{run_name}_")
            and (p / "winner_refit_trainval" / "config.yaml").exists()]
    return max(done, key=lambda p: p.name) if done else None


def unfinished_run(output_dir: str, run_name: str) -> Path | None:
    base = ROOT / output_dir
    if not base.exists():
        return None
    runs = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(f"{run_name}_")
            and (p / "optuna.db").exists()
            and not (p / "winner_refit_trainval" / "config.yaml").exists()]
    return max(runs, key=lambda p: p.name) if runs else None


def step0_check(device: str) -> None:
    banner("Step 0: environment and inputs")
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    if sys.version_info < (3, 11):
        raise SystemExit("[failed] Python 3.11 or newer is required.")
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        pip_names = {"sklearn": "scikit-learn", "yaml": "pyyaml"}
        names = " ".join(pip_names.get(m, m) for m in missing)
        raise SystemExit(f"[failed] missing packages: {missing}\nInstall with: {sys.executable} -m pip install {names}")
    import torch
    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("[failed] --device cuda was given but CUDA is not available.")
    for path in [NPZ, TOTAL_CSV, FEATURE_CSV]:
        if not path.exists():
            raise SystemExit(f"[failed] input not found: {path.relative_to(ROOT)}")
        print(f"found: {path.relative_to(ROOT)}")


def step1_data(followup_month_column: str) -> None:
    banner("Step 1: data preparation")
    if (ROOT / CV_FOLD_ROOT).exists() and (ROOT / "data/splits/gru_mortstat_1114_seed42").exists():
        print("Processed data and splits already exist; skipped. Delete data/splits/*1114* to rebuild.")
        return
    run(["scripts/data/nhanes1114/run_data_pipeline.py", "--npz", str(NPZ),
         "--followup-month-column", followup_month_column])


def tune(model_id: str, config: str, output_dir: str, device: str, run_name: str, smoke: bool) -> Path:
    done = finished_run(output_dir, run_name)
    if done is not None:
        print(f"{model_id} already tuned: {done.relative_to(ROOT)}; skipped.")
        return done
    overrides = [f"device={device}"] + (SMOKE_OVERRIDES if smoke else [])
    args = ["scripts/experiments/training/run_tuning.py", "--config", config, "--run-name", run_name]
    partial = unfinished_run(output_dir, run_name)
    if partial is not None:
        print(f"Resuming {partial.relative_to(ROOT)}")
        args = ["scripts/experiments/training/run_tuning.py", "--config", config, "--run-name", partial.name,
                "--resume"]
    run(args + ["--skip-report", "--overrides", *overrides])
    done = finished_run(output_dir, run_name)
    if done is None:
        raise SystemExit(f"[failed] {model_id}: tuning finished but winner_refit_trainval/config.yaml is missing.")
    print(f"{model_id}: {done.relative_to(ROOT)}")
    return done


def step2_fitbit(device: str, run_name: str, smoke: bool) -> None:
    banner("Step 2: activity-only GRU tuning and winner refit")
    tune(*FITBIT, device=device, run_name=run_name, smoke=smoke)


def step3_backbone(run_name: str) -> None:
    banner("Step 3: copy the activity-only winner backbone into the covariate configs")
    done = finished_run(FITBIT[2], run_name)
    if done is None:
        raise SystemExit("[failed] step 2 has not finished.")
    run(["scripts/experiments/nhanes1114/finalize_configs.py", "backbone",
         "--winner-config", str(done / "winner_refit_trainval" / "config.yaml")])


def step4_covariates(device: str, run_name: str, smoke: bool) -> None:
    banner("Step 4: covariate GRU tuning and winner refit")
    for model_id, config, output_dir in COVARIATE_MODELS:
        print(f"\n--- {model_id} ---")
        tune(model_id, config, output_dir, device=device, run_name=run_name, smoke=smoke)


def step5_cv(device: str, run_name: str, smoke: bool) -> None:
    banner("Step 5: 5-fold CV and MotionAge")
    pairs = []
    for model_id, _, output_dir in [FITBIT, *COVARIATE_MODELS]:
        done = finished_run(output_dir, run_name)
        if done is None:
            raise SystemExit(f"[failed] {model_id} has no finished tuning run; run steps 2 and 4 first.")
        pairs += ["--model", f"{model_id}={done.relative_to(ROOT).as_posix()}"]
    run(["scripts/experiments/nhanes1114/finalize_configs.py", "cv-study", *pairs])
    args = ["scripts/experiments/training/run_mortality_cv.py", "--study-config", CV_STUDY_CONFIG,
            "--fold-root", CV_FOLD_ROOT, "--device-override", device, "--resume-existing"]
    if smoke:
        args += ["--fold", "fold_0", "--fixed-epochs-override", "1"]
    run(args)
    print(f"\nCV and MotionAge outputs: {CV_STUDY_ROOT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NHANES 2011-2014 GRU mortality workflow.")
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    parser.add_argument("--device", default="cpu", help="cpu (as in the 2003-2006 configs) or cuda")
    parser.add_argument("--followup-month-column", default="permth_int", choices=["permth_int", "permth_exm"])
    parser.add_argument("--run-name", default="official",
                        help="prefix of the tuning run folders; a timestamp is appended")
    parser.add_argument("--smoke", action="store_true", help="tiny budget to test the workflow only")
    args = parser.parse_args()

    os.chdir(ROOT)
    print(f"Repository root: {ROOT}")
    step0_check(args.device)
    actions = {
        1: lambda: step1_data(args.followup_month_column),
        2: lambda: step2_fitbit(args.device, args.run_name, args.smoke),
        3: lambda: step3_backbone(args.run_name),
        4: lambda: step4_covariates(args.device, args.run_name, args.smoke),
        5: lambda: step5_cv(args.device, args.run_name, args.smoke),
    }
    for step in args.steps:
        actions[step]()


if __name__ == "__main__":
    main()
