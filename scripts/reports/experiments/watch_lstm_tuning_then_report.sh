#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TUNING_DIR="${1:-$ROOT_DIR/experiments/lstm_age_tune_scratch/tuning_202602220227}"
RUN_NAME="$(basename "$TUNING_DIR")"
RUN_PATTERN="${2:-scripts/experiments/training/run_tuning.py --config configs/experiments/lstm/fitbit_finetune.yaml --resume --run-name $RUN_NAME}"
LOG_FILE="${3:-$TUNING_DIR/reports/lstm_tuning_watch.log}"

mkdir -p "$(dirname "$LOG_FILE")"

{
  echo "[watch] start $(date '+%Y-%m-%d %H:%M:%S')"
  echo "[watch] tuning_dir=$TUNING_DIR"
  echo "[watch] run_pattern=$RUN_PATTERN"

  while pgrep -f "$RUN_PATTERN" >/dev/null; do
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    if [[ -f "$TUNING_DIR/optuna.db" ]]; then
      if states="$(sqlite3 "$TUNING_DIR/optuna.db" "select state||':'||count(*) from trials group by state order by state;" 2>/dev/null)"; then
        echo "[watch][$ts] $(echo "$states" | tr '\n' ' ')"
      else
        echo "[watch][$ts] optuna.db busy; retrying"
      fi
    else
      echo "[watch][$ts] waiting for optuna.db..."
    fi
    sleep 60
  done

  echo "[watch] run process ended $(date '+%Y-%m-%d %H:%M:%S')"
  if [[ -f "$TUNING_DIR/optuna.db" ]]; then
    sqlite3 "$TUNING_DIR/optuna.db" "select state||':'||count(*) from trials group by state order by state;" || true
  fi

  if [[ ! -f "$TUNING_DIR/tuning_summary.json" || ! -f "$TUNING_DIR/best_config.yaml" ]]; then
    echo "[watch] missing tuning_summary.json or best_config.yaml; cannot render report"
    exit 1
  fi

  echo "[watch] generating report..."
  "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/reports/experiments/lstm_tuning_best_trial_report.py" \
    --tuning-dir "$TUNING_DIR"
  echo "[watch] report generation done $(date '+%Y-%m-%d %H:%M:%S')"
} >>"$LOG_FILE" 2>&1
