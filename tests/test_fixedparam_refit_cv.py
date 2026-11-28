from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis.motionage.fixedparam_refit import (
    FixedParamModelSpec,
    _load_refit_split_ids,
    default_gru_family_specs,
    run_fixedparam_refit_and_motionage,
    run_fixedparam_stage1_refit,
)


def test_load_refit_split_ids_supports_train_test_only_fold_layout(tmp_path: Path) -> None:
    split_dir = tmp_path / "fold_0"
    split_dir.mkdir()
    pd.DataFrame({"SEQN": [5, 1, 3]}).to_csv(split_dir / "train_ids.csv", index=False)
    pd.DataFrame({"SEQN": [9, 8]}).to_csv(split_dir / "test_ids.csv", index=False)

    loaded = _load_refit_split_ids(split_dir, "SEQN")

    assert set(loaded.keys()) == {"train", "test"}
    assert loaded["train"].tolist() == [5, 1, 3]
    assert loaded["test"].tolist() == [9, 8]


def test_default_gru_family_specs_use_level12_ids(tmp_path: Path) -> None:
    model_ids = [spec.model_id for spec in default_gru_family_specs(tmp_path)]

    assert "gru_level12_latefusion" in model_ids
    assert "gru_level12_residual" in model_ids
    assert "gru_level2_latefusion" not in model_ids


def test_run_fixedparam_stage1_refit_skips_completed_output_when_resume_existing(tmp_path: Path) -> None:
    split_dir = tmp_path / "fold_0"
    split_dir.mkdir()
    output_dir = tmp_path / "refit"
    (output_dir / "checkpoints").mkdir(parents=True)
    (output_dir / "metrics").mkdir(parents=True)

    manifest = {"device": "cpu", "fixed_epochs": 18, "fit_mode": "train_plus_val_fixed_epochs_fixedparams"}
    metrics = {"test": {"auroc": 0.81, "auprc": 0.22}}

    (output_dir / "config.yaml").write_text("experiment: {}\n", encoding="utf-8")
    (output_dir / "checkpoints" / "best_model.pt").write_bytes(b"checkpoint")
    (output_dir / "metrics" / "final_metrics_eval_only.json").write_text(
        json.dumps(metrics),
        encoding="utf-8",
    )
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = run_fixedparam_stage1_refit(
        source_stage1_config_path=tmp_path / "missing_source_config.yaml",
        split_dir=split_dir,
        output_dir=output_dir,
        resume_existing=True,
    )

    assert result["manifest"] == manifest
    assert result["metrics"] == metrics
    assert result["config_path"] == output_dir / "config.yaml"
    assert result["checkpoint_path"] == output_dir / "checkpoints" / "best_model.pt"


def test_run_fixedparam_refit_and_motionage_skips_completed_output_when_resume_existing(
    monkeypatch,
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "fold_0"
    split_dir.mkdir()
    output_root = tmp_path / "cv_outputs" / "gru_fitbit_only" / "fold_0"
    output_root.mkdir(parents=True)

    summary = {
        "model_id": "gru_fitbit_only",
        "fold": "fold_0",
        "official_test_auroc": 0.81,
        "official_test_auprc": 0.24,
    }
    (output_root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(output_root / "summary.csv", index=False)

    def fail(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("completed two-stage output should be reused instead of recomputed")

    monkeypatch.setattr("src.analysis.motionage.fixedparam_refit.run_fixedparam_stage1_refit", fail)
    monkeypatch.setattr("src.analysis.motionage.fixedparam_refit.run_motionage_analysis_from_config", fail)

    result = run_fixedparam_refit_and_motionage(
        spec=FixedParamModelSpec(
            model_id="gru_fitbit_only",
            source_stage1_config_path=tmp_path / "winner_refit_trainval" / "config.yaml",
            analysis_template_path=tmp_path / "analysis.yaml",
        ),
        split_dir=split_dir,
        output_root=output_root,
        resume_existing=True,
    )

    assert result["summary"] == summary
    assert result["stage1_refit"] is None
    assert result["motionage"] is None
