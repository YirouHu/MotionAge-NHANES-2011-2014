from __future__ import annotations

import json
from pathlib import Path

from scripts.reports.experiments.gru_covariates_core_v1_report import (
    completed_variants,
    load_study_manifest,
)


def test_load_study_manifest_prefers_primary_filename(tmp_path: Path) -> None:
    primary_payload = {"study_id": "primary"}
    legacy_payload = {"study_id": "legacy"}
    (tmp_path / "study_manifest.json").write_text(json.dumps(primary_payload), encoding="utf-8")
    (tmp_path / "step11_manifest.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    manifest = load_study_manifest(tmp_path)

    assert manifest == primary_payload


def test_load_study_manifest_accepts_legacy_filename(tmp_path: Path) -> None:
    legacy_payload = {"study_id": "legacy"}
    (tmp_path / "step11_manifest.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

    manifest = load_study_manifest(tmp_path)

    assert manifest == legacy_payload


def test_completed_variants_filters_and_sorts() -> None:
    manifest = {
        "variants": [
            {"variant_id": "b", "order": 2, "status": "completed", "scorecard": {"test_mae": 2.0}},
            {"variant_id": "skip_failed", "order": 1, "status": "failed", "scorecard": {"test_mae": 3.0}},
            {"variant_id": "skip_missing", "order": 3, "status": "completed"},
            {"variant_id": "a", "order": 1, "status": "completed", "scorecard": {"test_mae": 1.0}},
        ]
    }

    variants = completed_variants(manifest)

    assert [variant["variant_id"] for variant in variants] == ["a", "b"]
