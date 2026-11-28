from __future__ import annotations

import json
import logging
from pathlib import Path

from src.training import mortality_cv


def test_run_fold_job_calls_the_full_two_stage_pipeline(monkeypatch, tmp_path: Path) -> None:
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()

    output_root = tmp_path / "cv_outputs" / "gru_fitbit_only" / "fold_0"
    spec = mortality_cv.build_fold_refit_spec(
        model_id="gru_fitbit_only",
        family="gru",
        source_config_path=tmp_path / "winner_refit_config.yaml",
        analysis_template_path=tmp_path / "motionage.yaml",
        official_feature_set="motionage_accel",
        fold_dir=fold_dir,
        output_root=tmp_path / "cv_outputs",
        training_seed=42,
    )

    def fake_two_stage_run(**kwargs):
        return {
            "summary": {
                "model_id": "gru_fitbit_only",
                "fold": "fold_0",
                "official_feature_set": "motionage_accel",
                "official_test_auroc": 0.81,
                "official_test_auprc": 0.23,
                "stage2_metrics_path": str(output_root / "motionage_no_clamp" / "secondary_models" / "secondary_metrics.csv"),
                "stage2_participant_predictions_path": str(
                    output_root / "motionage_no_clamp" / "secondary_models" / "participant_predictions.csv"
                ),
            },
            "stage1_refit": {"manifest": {"device": "cpu"}},
        }

    monkeypatch.setattr(mortality_cv, "run_fixedparam_refit_and_motionage", fake_two_stage_run)

    payload = mortality_cv._run_fold_job(
        spec=spec,
        device_override="cpu",
        fixed_epochs_override=None,
        rerun_existing=True,
        resume_existing=False,
    )

    assert payload["status"] == "completed"
    assert payload["official_feature_set"] == "motionage_accel"
    assert payload["official_test_auroc"] == 0.81

    summary_path = Path(payload["fold_summary_path"])
    assert json.loads(summary_path.read_text(encoding="utf-8"))["official_test_auprc"] == 0.23


def test_run_fold_job_forwards_fixed_epochs_override(monkeypatch, tmp_path: Path) -> None:
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()

    spec = mortality_cv.build_fold_refit_spec(
        model_id="transformer_level1_latefusion",
        family="transformer",
        source_config_path=tmp_path / "winner_refit_config.yaml",
        analysis_template_path=tmp_path / "motionage.yaml",
        official_feature_set="motionage_accel",
        fold_dir=fold_dir,
        output_root=tmp_path / "cv_outputs",
        training_seed=42,
    )
    seen: dict[str, object] = {}

    def fake_two_stage_run(**kwargs):
        seen.update(kwargs)
        return {
            "summary": {
                "model_id": "transformer_level1_latefusion",
                "fold": "fold_0",
                "official_feature_set": "motionage_accel",
                "official_test_auroc": 0.9,
                "official_test_auprc": 0.4,
                "stage2_metrics_path": "unused.csv",
                "stage2_participant_predictions_path": "unused_predictions.csv",
            },
            "stage1_refit": {"manifest": {"device": "cpu"}},
        }

    monkeypatch.setattr(mortality_cv, "run_fixedparam_refit_and_motionage", fake_two_stage_run)

    payload = mortality_cv._run_fold_job(
        spec=spec,
        device_override="cpu",
        fixed_epochs_override=15,
        rerun_existing=True,
        resume_existing=False,
    )

    assert payload["status"] == "completed"
    assert seen["fixed_epochs_override"] == 15


def test_run_fold_job_forwards_resume_existing_and_appends_log(monkeypatch, tmp_path: Path) -> None:
    fold_dir = tmp_path / "fold_0"
    fold_dir.mkdir()

    spec = mortality_cv.build_fold_refit_spec(
        model_id="transformer_level1_latefusion",
        family="transformer",
        source_config_path=tmp_path / "winner_refit_config.yaml",
        analysis_template_path=tmp_path / "motionage.yaml",
        official_feature_set="motionage_accel",
        fold_dir=fold_dir,
        output_root=tmp_path / "cv_outputs",
        training_seed=42,
    )
    spec.output_root.mkdir(parents=True, exist_ok=True)
    existing_log = spec.output_root / "fold.log"
    existing_log.write_text("existing log line\n", encoding="utf-8")

    seen: dict[str, object] = {}

    def fake_two_stage_run(**kwargs):
        seen.update(kwargs)
        print("resume run line")
        return {
            "summary": {
                "model_id": "transformer_level1_latefusion",
                "fold": "fold_0",
                "official_feature_set": "motionage_accel",
                "official_test_auroc": 0.9,
                "official_test_auprc": 0.4,
                "stage2_metrics_path": "unused.csv",
                "stage2_participant_predictions_path": "unused_predictions.csv",
            },
            "stage1_refit": {"manifest": {"device": "cpu"}},
        }

    monkeypatch.setattr(mortality_cv, "run_fixedparam_refit_and_motionage", fake_two_stage_run)

    payload = mortality_cv._run_fold_job(
        spec=spec,
        device_override="cpu",
        fixed_epochs_override=None,
        rerun_existing=True,
        resume_existing=True,
    )

    log_text = existing_log.read_text(encoding="utf-8")
    assert payload["status"] == "completed"
    assert seen["resume_existing"] is True
    assert "existing log line" in log_text
    assert "resume run line" in log_text


def test_configure_fold_logging_routes_module_logs(tmp_path: Path) -> None:
    log_path = tmp_path / "fold.log"
    root_logger = logging.getLogger()
    previous_handlers = list(root_logger.handlers)
    previous_level = root_logger.level

    try:
        with log_path.open("w", encoding="utf-8") as handle:
            logger = mortality_cv._configure_fold_logging(handle, logger_name="mortality_cv.test.fold_0")
            logger.info("cv logger line")
            logging.getLogger("src.training.trainer").info("trainer logger line")
            for handler in logging.getLogger().handlers:
                handler.flush()
        text = log_path.read_text(encoding="utf-8")
    finally:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
        for handler in previous_handlers:
            root_logger.addHandler(handler)
        root_logger.setLevel(previous_level)

    assert "cv logger line" in text
    assert "trainer logger line" in text
