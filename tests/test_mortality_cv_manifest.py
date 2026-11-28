from __future__ import annotations

from pathlib import Path

from src.utils.config import load_yaml_config


def test_primary_cv_manifest_matches_the_requested_total_scope() -> None:
    config = load_yaml_config("configs/experiments/mortstat_cv/deep_models_primary_60m.yaml")
    assert config["study"]["study_id"] == "mortality_cv_primary_60m"
    assert [row["model_id"] for row in config["models"]] == [
        "gru_fitbit_only",
        "gru_age_only_latefusion",
        "gru_age_only_residual",
        "gru_level1_latefusion",
        "gru_level1_residual",
        "transformer_fitbit_only",
        "transformer_age_only_latefusion",
        "transformer_age_only_residual",
        "transformer_level1_latefusion",
        "transformer_level1_residual",
    ]


def test_primary_cv_manifest_promotes_all_ready_transformer_variants_into_active_models() -> None:
    config = load_yaml_config("configs/experiments/mortstat_cv/deep_models_primary_60m.yaml")
    assert config.get("not_ready_models", []) == []
    active_model_ids = [row["model_id"] for row in config["models"]]
    assert "transformer_level1_latefusion" in active_model_ids
    assert "transformer_age_only_residual" in active_model_ids
    assert "transformer_level1_residual" in active_model_ids
    assert "gru_level12_latefusion" not in active_model_ids


def test_motionage_template_freezes_the_stage2_registry_for_cv() -> None:
    config = load_yaml_config("configs/analysis/motionage/winner_refit_binary_60m_no_clamp.yaml")
    assert config["analysis"]["official_feature_set"] == "motionage_accel"
    assert config["mapping"]["fit_partitions"] == ["train"]
    assert [row["name"] for row in config["secondary_evaluation"]["feature_sets"] if row["enabled"]] == [
        "chronological_age_baseline",
        "motionage_raw",
        "motionage_accel",
        "stage1_probability",
    ]


def test_all_primary_manifest_source_configs_exist() -> None:
    config = load_yaml_config("configs/experiments/mortstat_cv/deep_models_primary_60m.yaml")
    for row in config["models"]:
        assert Path(row["source_config_path"]).exists(), row["source_config_path"]
