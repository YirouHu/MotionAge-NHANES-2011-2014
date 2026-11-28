"""MotionAge posthoc analysis package."""

from src.analysis.motionage.artifacts import ensure_output_layout, write_csv, write_json, write_yaml
from src.analysis.motionage.bootstrap import bootstrap_binary_auroc
from src.analysis.motionage.fixedparam_refit import (
    FixedParamModelSpec,
    build_fixedparam_motionage_config,
    build_gru_batch_summary,
    default_gru_family_specs,
    run_fixedparam_refit_and_motionage,
    run_fixedparam_stage1_refit,
)
from src.analysis.motionage.mapping import (
    MotionAgeMapping,
    apply_motionage_mapping,
    fit_motionage_mapping,
    mapping_to_jsonable,
)
from src.analysis.motionage.pipeline import run_motionage_analysis_from_config
from src.analysis.motionage.schema import load_motionage_analysis_config
from src.analysis.motionage.secondary_models import run_secondary_evaluation
from src.analysis.motionage.source_models import export_participant_predictions

__all__ = [
    "FixedParamModelSpec",
    "MotionAgeMapping",
    "apply_motionage_mapping",
    "bootstrap_binary_auroc",
    "build_fixedparam_motionage_config",
    "build_gru_batch_summary",
    "default_gru_family_specs",
    "ensure_output_layout",
    "export_participant_predictions",
    "fit_motionage_mapping",
    "load_motionage_analysis_config",
    "mapping_to_jsonable",
    "run_fixedparam_refit_and_motionage",
    "run_fixedparam_stage1_refit",
    "run_motionage_analysis_from_config",
    "run_secondary_evaluation",
    "write_csv",
    "write_json",
    "write_yaml",
]
