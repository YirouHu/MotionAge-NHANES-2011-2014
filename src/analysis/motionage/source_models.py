"""Source-model adapters for MotionAge analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src.baselines.mortstat_covariates import build_design_matrix, prepare_split_tables
from src.data.splits import load_precomputed_id_splits
from src.analysis.motionage.schema import normalize_partition_name, resolve_reference_path
from src.preprocessing.covariates import fit_static_covariate_preprocessor, transform_static_covariates
from src.training.data_pipeline import (
    apply_data_artifacts_to_config,
    build_all_dataloaders,
    build_eval_dataloaders,
    load_and_merge,
    split_ids,
)
from src.training.evaluate import align_meta_to_predictions, predict
from src.training.runtime import configure_torch_cpu_threads
from src.training.task import resolve_task_type
from src.training.trainer import build_model, get_device
from src.utils.config import load_yaml_config
from src.utils.metrics import logits_to_probabilities


def export_participant_predictions(
    analysis_config: dict[str, Any],
    *,
    analysis_config_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Dispatch to the configured source-model adapter."""
    adapter = str(analysis_config["source_model"]["adapter"]).strip().lower()
    if adapter in {"winner_refit_binary", "gru_winner_refit_binary", "transformer_winner_refit_binary"}:
        return _export_winner_refit_binary(
            analysis_config,
            analysis_config_path=analysis_config_path,
            adapter_name=adapter,
        )
    if adapter == "covariate_baseline_logreg_manifest":
        return _export_covariate_baseline_logreg_manifest(
            analysis_config,
            analysis_config_path=analysis_config_path,
        )
    raise ValueError(f"Unsupported source_model.adapter '{adapter}'.")


def _export_winner_refit_binary(
    analysis_config: dict[str, Any],
    *,
    analysis_config_path: Path,
    adapter_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source_cfg = analysis_config["source_model"]
    prediction_cfg = analysis_config["participant_predictions"]

    stage1_config_path = Path(source_cfg["stage1_config_path"]).resolve()
    checkpoint_path = Path(source_cfg["checkpoint_path"]).resolve()
    stage1_config = load_yaml_config(stage1_config_path)
    stage1_config = _resolve_stage1_runtime_paths(stage1_config, config_path=stage1_config_path)

    if resolve_task_type(stage1_config) != "binary_classification":
        raise ValueError("MotionAge v1 currently supports only binary classification source models.")

    configure_torch_cpu_threads(stage1_config, None)
    device = get_device(stage1_config)
    source_df = load_and_merge(stage1_config)
    original_splits = _load_stage1_source_splits(source_df, stage1_config)
    adapter_splits, export_map, preprocessing_fit_partition = _build_winner_refit_export_layout(original_splits)

    data = build_all_dataloaders(
        source_df,
        adapter_splits,
        stage1_config,
        device_is_cuda=device.type == "cuda",
    )
    hydrated_config = apply_data_artifacts_to_config(stage1_config, data.get("artifacts", {}))
    eval_loaders = build_eval_dataloaders(
        data["arrays"],
        hydrated_config,
        device_is_cuda=device.type == "cuda",
    )

    model = build_model(hydrated_config).to(device)
    raw_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(_extract_state_dict(raw_ckpt), strict=True)

    id_column = str(hydrated_config["data"]["id_column"])
    target_column = str(hydrated_config["data"]["target_column"])
    metadata_columns = [str(column) for column in prediction_cfg.get("metadata_columns", [])]
    metadata_table = _build_participant_metadata(
        source_df=source_df,
        prediction_cfg=prediction_cfg,
        stage1_config=hydrated_config,
        config_path=stage1_config_path,
        id_column=id_column,
        metadata_columns=metadata_columns,
    )

    rows: list[pd.DataFrame] = []
    for partition_name, loader_key in export_map.items():
        logits, targets = predict(model, eval_loaders[loader_key], device)
        split_rows = _build_participant_split_frame(
            partition=partition_name,
            logits=logits,
            targets=targets,
            meta=data["arrays"][loader_key]["meta"],
            id_column=id_column,
            target_column=target_column,
            include_participant_logit=bool(prediction_cfg.get("include_participant_logit", True)),
        )
        split_rows = split_rows.merge(metadata_table, on=id_column, how="left", validate="one_to_one")
        rows.append(split_rows)

    participant_table = pd.concat(rows, ignore_index=True)
    _validate_metadata_coverage(participant_table, id_column=id_column, metadata_columns=metadata_columns)

    source_info = {
        "adapter": adapter_name,
        "model_type": str(hydrated_config.get("model", {}).get("type", "")),
        "stage1_config_path": str(stage1_config_path),
        "checkpoint_path": str(checkpoint_path),
        "refit_dir": str(checkpoint_path.parent.parent),
        "id_column": id_column,
        "target_column": target_column,
        "metadata_columns": metadata_columns,
        "original_partition_counts": {
            "train": int(len(original_splits["train"])),
            "validation": int(len(original_splits.get("val", np.asarray([])))),
            "test": int(len(original_splits["test"])),
        },
        "preprocessing_fit_partition": preprocessing_fit_partition,
    }
    return participant_table, source_info


def _build_winner_refit_export_layout(
    original_splits: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, str], str]:
    normalized = {
        split_name: np.sort(np.unique(np.asarray(ids)))
        for split_name, ids in original_splits.items()
    }
    if {"train", "val", "test"}.issubset(normalized):
        combined_train = np.sort(np.unique(np.concatenate([normalized["train"], normalized["val"]])))
        return (
            {
                "train": combined_train,
                "train_source": normalized["train"],
                "validation": normalized["val"],
                "test": normalized["test"],
            },
            {"train": "train_source", "validation": "validation", "test": "test"},
            "train+validation",
        )
    if {"train", "test"}.issubset(normalized) and "val" not in normalized:
        return (
            {
                "train": normalized["train"],
                "test": normalized["test"],
            },
            {"train": "train", "test": "test"},
            "train",
        )
    raise KeyError("winner_refit_binary export requires either train/test or train/val/test splits.")


def _load_stage1_source_splits(
    source_df: pd.DataFrame,
    stage1_config: dict[str, Any],
) -> dict[str, np.ndarray]:
    split_cfg = dict(stage1_config.get("split", {}))
    id_column = str(stage1_config["data"]["id_column"])
    precomputed_dir = split_cfg.get("precomputed_dir")
    split_mode = str(split_cfg.get("mode", "")).strip().lower()
    if split_mode == "precomputed" and precomputed_dir:
        split_dir = Path(str(precomputed_dir)).resolve()
        train_csv = split_dir / "train_ids.csv"
        test_csv = split_dir / "test_ids.csv"
        val_csv = split_dir / "val_ids.csv"
        if train_csv.exists() and test_csv.exists() and not val_csv.exists():
            return {
                "train": pd.read_csv(train_csv)[id_column].to_numpy(),
                "test": pd.read_csv(test_csv)[id_column].to_numpy(),
            }
        return load_precomputed_id_splits(split_dir, id_column=id_column)
    return split_ids(source_df, stage1_config)


def _export_covariate_baseline_logreg_manifest(
    analysis_config: dict[str, Any],
    *,
    analysis_config_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source_cfg = analysis_config["source_model"]
    prediction_cfg = analysis_config["participant_predictions"]

    run_manifest_path = Path(source_cfg["run_manifest_path"]).resolve()
    run_manifest = pd.read_json(run_manifest_path, typ="series").to_dict()

    feature_selection = dict(run_manifest["feature_selection"])
    id_column = str(feature_selection["id_column"])
    target_column = str(feature_selection["target_column"])
    numeric_columns = [str(column) for column in feature_selection.get("numeric_columns", [])]
    categorical_columns = [str(column) for column in feature_selection.get("categorical_columns", [])]

    raw_path = resolve_reference_path(str(feature_selection["source_parquet"]), config_path=run_manifest_path)
    split_dir = resolve_reference_path(str(run_manifest["split_dir"]), config_path=run_manifest_path)
    raw_df = pd.read_parquet(raw_path)
    split_ids = load_precomputed_id_splits(split_dir, id_column=id_column)
    split_tables = prepare_split_tables(
        raw_df,
        split_ids=split_ids,
        id_column=id_column,
        target_column=target_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    train_feature_table = split_tables["train"][[id_column, *numeric_columns, *categorical_columns]].copy()
    preprocessor = fit_static_covariate_preprocessor(
        train_feature_table,
        id_column=id_column,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    transformed = {
        split_name: transform_static_covariates(
            split_table[[id_column, *numeric_columns, *categorical_columns]],
            preprocessor,
        )
        for split_name, split_table in split_tables.items()
    }

    design_by_split: dict[str, np.ndarray] = {}
    targets_by_split: dict[str, np.ndarray] = {}
    ids_by_split: dict[str, np.ndarray] = {}
    for split_name, split_table in split_tables.items():
        design_matrix, _feature_names = build_design_matrix(
            transformed[split_name],
            preprocessor=preprocessor,
        )
        design_by_split[split_name] = design_matrix
        ids_by_split[split_name] = split_table[id_column].to_numpy()
        targets_by_split[split_name] = pd.to_numeric(
            split_table[target_column],
            errors="coerce",
        ).to_numpy(dtype=np.int64)

    y_train = targets_by_split["train"]
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Train split must include both mortality classes for logistic regression replay.")
    pos_weight = float(negative_count / positive_count)

    random_seed = int(run_manifest.get("random_seed", 42))
    model = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        class_weight={0: 1.0, 1: pos_weight},
        random_state=random_seed,
    )
    model.fit(design_by_split["train"], y_train)

    probabilities = {
        split_name: model.predict_proba(matrix)[:, 1].astype(np.float64)
        for split_name, matrix in design_by_split.items()
    }

    rows: list[pd.DataFrame] = []
    include_participant_logit = bool(prediction_cfg.get("include_participant_logit", True))
    for split_name in ("train", "val", "test"):
        frame = pd.DataFrame(
            {
                id_column: ids_by_split[split_name],
                "split": normalize_partition_name(split_name),
                target_column: targets_by_split[split_name],
                "participant_probability": probabilities[split_name],
                "n_windows": np.ones_like(targets_by_split[split_name], dtype=np.int64),
            }
        )
        if include_participant_logit:
            clipped = np.clip(frame["participant_probability"].to_numpy(dtype=np.float64), 1.0e-7, 1.0 - 1.0e-7)
            frame["participant_logit"] = np.log(clipped / (1.0 - clipped))
        rows.append(frame)
    participant_table = pd.concat(rows, ignore_index=True)

    metadata_columns = [str(column) for column in prediction_cfg.get("metadata_columns", [])]
    metadata_table = _build_participant_metadata(
        source_df=raw_df,
        prediction_cfg=prediction_cfg,
        stage1_config={"data": {}},
        config_path=analysis_config_path,
        id_column=id_column,
        metadata_columns=metadata_columns,
    )
    participant_table = participant_table.merge(metadata_table, on=id_column, how="left", validate="many_to_one")
    _validate_metadata_coverage(participant_table, id_column=id_column, metadata_columns=metadata_columns)

    source_info = {
        "adapter": "covariate_baseline_logreg_manifest",
        "run_manifest_path": str(run_manifest_path),
        "baseline_output_dir": str(run_manifest_path.parent),
        "id_column": id_column,
        "target_column": target_column,
        "metadata_columns": metadata_columns,
        "variant_id": str(run_manifest.get("variant_id", "")),
        "original_partition_counts": {
            "train": int(len(split_ids["train"])),
            "validation": int(len(split_ids["val"])),
            "test": int(len(split_ids["test"])),
        },
        "preprocessing_fit_partition": "train",
    }
    return participant_table, source_info


def _resolve_stage1_runtime_paths(
    config: dict[str, Any],
    *,
    config_path: Path,
) -> dict[str, Any]:
    """Resolve stage-1 runtime paths relative to the saved stage-1 config."""
    resolved = dict(config)
    data_cfg = dict(resolved.get("data", {}))
    if "parquet_path" in data_cfg:
        data_cfg["parquet_path"] = str(resolve_reference_path(data_cfg["parquet_path"], config_path=config_path))

    cov_cfg = data_cfg.get("covariates")
    if isinstance(cov_cfg, dict):
        cov_cfg = dict(cov_cfg)
        if "parquet_path" in cov_cfg:
            cov_cfg["parquet_path"] = str(resolve_reference_path(cov_cfg["parquet_path"], config_path=config_path))
        metadata_path = cov_cfg.get("metadata_path")
        if metadata_path not in (None, "", "null"):
            cov_cfg["metadata_path"] = str(resolve_reference_path(metadata_path, config_path=config_path))
        data_cfg["covariates"] = cov_cfg
    resolved["data"] = data_cfg

    split_cfg = dict(resolved.get("split", {}))
    precomputed_dir = split_cfg.get("precomputed_dir")
    if precomputed_dir not in (None, "", "null"):
        split_cfg["precomputed_dir"] = str(resolve_reference_path(precomputed_dir, config_path=config_path))
    resolved["split"] = split_cfg
    return resolved


def _extract_state_dict(raw: object) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state = raw["model_state_dict"]
        if not isinstance(state, dict):
            raise TypeError("checkpoint['model_state_dict'] is not a dict")
        return state
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"Unsupported checkpoint payload type: {type(raw)}")


def _build_participant_metadata(
    *,
    source_df: pd.DataFrame,
    prediction_cfg: dict[str, Any],
    stage1_config: dict[str, Any],
    config_path: Path,
    id_column: str,
    metadata_columns: list[str],
) -> pd.DataFrame:
    participant_ids = pd.DataFrame({id_column: sorted(source_df[id_column].drop_duplicates().tolist())})
    if not metadata_columns:
        return participant_ids

    merged = participant_ids.copy()
    remaining = list(metadata_columns)

    source_available = [column for column in remaining if column in source_df.columns]
    if source_available:
        source_table = _dedupe_by_id(source_df, id_column=id_column, columns=source_available)
        merged = merged.merge(source_table, on=id_column, how="left", validate="one_to_one")
        remaining = [column for column in remaining if column not in source_available]

    cov_cfg = stage1_config.get("data", {}).get("covariates")
    if remaining and isinstance(cov_cfg, dict) and bool(cov_cfg.get("enabled", False)):
        cov_path = resolve_reference_path(cov_cfg["parquet_path"], config_path=config_path)
        cov_id_column = str(cov_cfg.get("id_column", id_column))
        cov_df = pd.read_parquet(cov_path)
        cov_available = [column for column in remaining if column in cov_df.columns]
        if cov_available:
            cov_table = _dedupe_by_id(cov_df, id_column=cov_id_column, columns=cov_available)
            if cov_id_column != id_column:
                cov_table = cov_table.rename(columns={cov_id_column: id_column})
            merged = merged.merge(cov_table, on=id_column, how="left", validate="one_to_one")
            remaining = [column for column in remaining if column not in cov_available]

    metadata_sources = prediction_cfg.get("metadata_sources", [])
    for source in metadata_sources:
        if not remaining:
            break
        if not isinstance(source, dict):
            raise TypeError("participant_predictions.metadata_sources entries must be mappings.")
        parquet_path = source.get("parquet_path")
        if parquet_path in (None, "", "null"):
            raise KeyError("participant_predictions.metadata_sources entries require 'parquet_path'.")
        source_id_column = str(source.get("id_column", id_column))
        metadata_df = pd.read_parquet(parquet_path)
        requested_columns = source.get("columns")
        if requested_columns:
            requested_set = {str(column) for column in requested_columns}
            source_available = [
                column for column in remaining if column in requested_set and column in metadata_df.columns
            ]
        else:
            source_available = [column for column in remaining if column in metadata_df.columns]
        if not source_available:
            continue
        metadata_table = _dedupe_by_id(metadata_df, id_column=source_id_column, columns=source_available)
        if source_id_column != id_column:
            metadata_table = metadata_table.rename(columns={source_id_column: id_column})
        merged = merged.merge(metadata_table, on=id_column, how="left", validate="one_to_one")
        remaining = [column for column in remaining if column not in source_available]

    if remaining:
        raise KeyError(
            "Could not resolve metadata columns from source data, stage-1 covariate parquet, "
            f"or participant_predictions.metadata_sources: {remaining}"
        )

    return merged


def _dedupe_by_id(
    df: pd.DataFrame,
    *,
    id_column: str,
    columns: list[str],
) -> pd.DataFrame:
    requested = [id_column, *columns]
    table = df[requested].drop_duplicates().copy()
    duplicated = table[id_column].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            f"Participant metadata must be one row per ID after deduplication, but '{id_column}' still has "
            f"{int(duplicated.sum())} duplicate rows."
        )
    return table.reset_index(drop=True)


def _build_participant_split_frame(
    *,
    partition: str,
    logits: np.ndarray,
    targets: np.ndarray,
    meta: pd.DataFrame,
    id_column: str,
    target_column: str,
    include_participant_logit: bool,
) -> pd.DataFrame:
    logits_arr = np.asarray(logits).reshape(-1)
    targets_arr = np.asarray(targets).reshape(-1)
    probs_arr = logits_to_probabilities(logits_arr)
    aligned_meta = align_meta_to_predictions(meta, logits_arr.shape[0])

    window_df = pd.DataFrame(
        {
            id_column: aligned_meta["id"].to_numpy(),
            "_window_probability": probs_arr,
            "_target": targets_arr,
        }
    )
    grouped = (
        window_df
        .groupby(id_column, as_index=False)
        .agg(
            participant_probability=("_window_probability", "mean"),
            n_windows=("_window_probability", "size"),
            **{target_column: ("_target", "first")},
        )
    )
    grouped["split"] = normalize_partition_name(partition)
    if include_participant_logit:
        clipped = np.clip(grouped["participant_probability"].to_numpy(dtype=np.float64), 1.0e-7, 1.0 - 1.0e-7)
        grouped["participant_logit"] = np.log(clipped / (1.0 - clipped))

    ordered_columns = [id_column, "split", target_column, "participant_probability"]
    if include_participant_logit:
        ordered_columns.append("participant_logit")
    ordered_columns.append("n_windows")
    return grouped[ordered_columns].copy()


def _validate_metadata_coverage(
    df: pd.DataFrame,
    *,
    id_column: str,
    metadata_columns: list[str],
) -> None:
    if not metadata_columns:
        return

    missing_mask = df[metadata_columns].isna().any(axis=1)
    if not bool(missing_mask.any()):
        return

    sample_ids = df.loc[missing_mask, id_column].astype(str).head(5).tolist()
    raise ValueError(
        "Participant metadata merge left missing values in requested metadata columns "
        f"{metadata_columns}. Example IDs: {sample_ids}"
    )
