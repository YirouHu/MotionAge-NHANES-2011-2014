"""Data pipeline: load → merge → split → window → DataLoader."""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import FitbitSequenceDataset, FitbitSequenceWithCovariatesDataset
from src.data.splits import (
    get_unique_ids,
    load_precomputed_id_splits,
    split_train_test_ids,
)
from src.data.windowing import create_windows_for_ids
from src.preprocessing.covariates import (
    build_static_covariate_table,
    fit_static_covariate_preprocessor,
    transform_static_covariates,
)
from src.preprocessing.load_data import load_demo_data
from src.preprocessing.nhanes_features import (
    LEVEL_1_CATEGORICAL_FEATURES,
    LEVEL_1_NUMERIC_FEATURES,
    get_feature_names,
)

logger = logging.getLogger(__name__)


def load_and_merge(config: dict[str, Any]) -> pd.DataFrame:
    """Load parquet and optionally merge an external target source."""
    data_cfg = config["data"]
    df = pd.read_parquet(data_cfg["parquet_path"])
    target = data_cfg["target_column"]
    id_col = data_cfg["id_column"]
    target_source = _resolve_target_source(data_cfg)

    if target_source == "parquet":
        if target not in df.columns:
            raise KeyError(
                f"Configured data.target_source=parquet but target column '{target}' "
                f"is missing from {data_cfg['parquet_path']}."
            )
        merged = df.dropna(subset=[target]).copy()
    else:
        demo = load_demo_data()
        demo = demo[[id_col, target]].drop_duplicates()
        merged = df.merge(demo, on=id_col, how="inner")
        merged = merged.dropna(subset=[target])

    logger.info(
        "Loaded %d rows, %d participants after target resolution (source=%s)",
        len(merged),
        merged[id_col].nunique(),
        target_source,
    )
    return merged


def _resolve_target_source(data_cfg: dict[str, Any]) -> str:
    """Resolve where the supervised target should come from."""
    configured = data_cfg.get("target_source")
    if configured in (None, "", "null"):
        return "demographics"

    source = str(configured).strip().lower()
    if source not in {"demographics", "parquet"}:
        raise ValueError(f"data.target_source must be 'demographics' or 'parquet', got '{configured}'.")
    return source


def _resolve_covariate_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve optional static covariate configuration from the data config."""
    data_cfg = config["data"]
    cov_cfg = data_cfg.get("covariates")
    if not isinstance(cov_cfg, dict) or not bool(cov_cfg.get("enabled", False)):
        return None

    data_id_column = str(data_cfg["id_column"])
    covariate_id_column = str(cov_cfg.get("id_column", data_id_column))
    parquet_path = str(cov_cfg.get("parquet_path", _default_covariate_parquet_path()))
    metadata_path = _resolve_covariate_metadata_path(cov_cfg, parquet_path)
    metadata = _load_covariate_metadata(metadata_path)
    selected_levels = _resolve_covariate_levels(cov_cfg, metadata)
    numeric_columns = _resolve_covariate_columns(
        cov_cfg=cov_cfg,
        metadata=metadata,
        selected_levels=selected_levels,
        kind="numeric",
    )
    categorical_columns = _resolve_covariate_columns(
        cov_cfg=cov_cfg,
        metadata=metadata,
        selected_levels=selected_levels,
        kind="categorical",
    )

    return {
        "data_id_column": data_id_column,
        "covariate_id_column": covariate_id_column,
        "parquet_path": parquet_path,
        "metadata_path": str(metadata_path) if metadata_path is not None else None,
        "selected_feature_levels": selected_levels,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }


def _default_covariate_parquet_path() -> str:
    """Pick the most likely participant-level covariate artifact in the workspace."""
    candidates = [
        Path("data/processed/nhanes_covariates/nhanes_covariates.parquet"),
        Path("data/processed/nhanes_covariates/nhanes_covariates_l1.parquet"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def _resolve_covariate_metadata_path(cov_cfg: dict[str, Any], parquet_path: str) -> Path | None:
    """Resolve an explicit or inferred metadata path for a covariate artifact."""
    configured = cov_cfg.get("metadata_path")
    if configured not in (None, "", "null"):
        return Path(str(configured))

    parquet = Path(parquet_path)
    candidates = [parquet.with_name("metadata.yaml")]
    if parquet.stem.startswith("nhanes_covariates_"):
        suffix = parquet.stem.removeprefix("nhanes_covariates_")
        candidates.insert(0, parquet.with_name(f"metadata_{suffix}.yaml"))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_covariate_metadata(metadata_path: Path | None) -> dict[str, Any] | None:
    """Load artifact metadata when available."""
    if metadata_path is None or not metadata_path.exists():
        return None

    loaded = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if loaded is None:
        return None
    if not isinstance(loaded, dict):
        raise ValueError(f"Covariate metadata must be a mapping: {metadata_path}")
    return loaded


def _resolve_covariate_levels(cov_cfg: dict[str, Any], metadata: dict[str, Any] | None) -> list[int] | None:
    """Resolve requested NHANES levels from config or artifact metadata."""
    configured_levels = cov_cfg.get("levels")
    if configured_levels is not None:
        return _normalize_feature_levels(configured_levels)

    if metadata is not None and "selected_feature_levels" in metadata:
        return _normalize_feature_levels(metadata["selected_feature_levels"])

    return None


def _resolve_covariate_columns(
    *,
    cov_cfg: dict[str, Any],
    metadata: dict[str, Any] | None,
    selected_levels: list[int] | None,
    kind: str,
) -> list[str]:
    """Resolve numeric or categorical covariate columns from config, levels, metadata, or L1 defaults."""
    config_key = f"{kind}_columns"
    metadata_key = f"selected_{kind}_columns"

    if config_key in cov_cfg:
        configured = cov_cfg[config_key]
        return [str(column) for column in configured]

    metadata_columns = None
    metadata_levels = None
    if metadata is not None and metadata_key in metadata:
        metadata_columns = [str(column) for column in metadata[metadata_key]]
        raw_metadata_levels = metadata.get("selected_feature_levels")
        if raw_metadata_levels is not None:
            metadata_levels = _normalize_feature_levels(raw_metadata_levels)

    if metadata_columns is not None and (selected_levels is None or metadata_levels == selected_levels):
        return metadata_columns

    if selected_levels is not None:
        return [str(column) for column in get_feature_names(levels=selected_levels, kind=kind)]

    if metadata_columns is not None:
        return metadata_columns

    if kind == "numeric":
        return list(LEVEL_1_NUMERIC_FEATURES)
    return list(LEVEL_1_CATEGORICAL_FEATURES)


def _normalize_feature_levels(levels: Any) -> list[int]:
    """Normalize NHANES levels while preserving order and removing duplicates."""
    if isinstance(levels, (int, np.integer, str)):
        raw_levels = [levels]
    else:
        raw_levels = list(levels)

    normalized: list[int] = []
    for raw_level in raw_levels:
        level = int(raw_level)
        if level not in {1, 2, 3}:
            raise ValueError(f"Unsupported NHANES feature level: {level}")
        if level not in normalized:
            normalized.append(level)

    if not normalized:
        raise ValueError("At least one NHANES feature level must be selected.")
    return normalized


def _prepare_static_covariates(
    df: pd.DataFrame,
    id_splits: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Load, split, and transform participant-level static covariates."""
    cov_cfg = _resolve_covariate_config(config)
    if cov_cfg is None:
        return None

    raw_covariates = pd.read_parquet(cov_cfg["parquet_path"])
    covariate_table = build_static_covariate_table(
        raw_covariates,
        id_column=cov_cfg["covariate_id_column"],
        numeric_columns=cov_cfg["numeric_columns"],
        categorical_columns=cov_cfg["categorical_columns"],
    )

    data_id_column = cov_cfg["data_id_column"]
    if cov_cfg["covariate_id_column"] != data_id_column:
        covariate_table = covariate_table.rename(columns={cov_cfg["covariate_id_column"]: data_id_column})

    wearable_participants = pd.DataFrame({data_id_column: get_unique_ids(df, id_column=data_id_column)})
    participant_covariates = wearable_participants.merge(covariate_table, on=data_id_column, how="left")

    split_tables: dict[str, pd.DataFrame] = {}
    participant_counts: dict[str, int] = {}
    participant_coverage: dict[str, int] = {}
    feature_columns = [*cov_cfg["numeric_columns"], *cov_cfg["categorical_columns"]]
    for split_name, ids in id_splits.items():
        split_id_set = set(np.asarray(ids).tolist())
        split_table = participant_covariates[participant_covariates[data_id_column].isin(split_id_set)].copy()
        split_table = build_static_covariate_table(
            split_table,
            id_column=data_id_column,
            numeric_columns=cov_cfg["numeric_columns"],
            categorical_columns=cov_cfg["categorical_columns"],
        )
        split_tables[split_name] = split_table
        participant_counts[split_name] = int(len(split_table))
        participant_coverage[split_name] = (
            int(split_table[feature_columns].notna().any(axis=1).sum()) if feature_columns else int(len(split_table))
        )

    preprocessor = fit_static_covariate_preprocessor(
        split_tables["train"],
        id_column=data_id_column,
        numeric_columns=cov_cfg["numeric_columns"],
        categorical_columns=cov_cfg["categorical_columns"],
    )

    transformed_by_split = {
        split_name: transform_static_covariates(split_table, preprocessor)
        for split_name, split_table in split_tables.items()
    }

    logger.info(
        "Prepared static covariates from %s | numeric=%d categorical=%d | participant coverage train=%d/%d val=%d/%d test=%d/%d",
        cov_cfg["parquet_path"],
        len(cov_cfg["numeric_columns"]),
        len(cov_cfg["categorical_columns"]),
        participant_coverage.get("train", 0),
        participant_counts.get("train", 0),
        participant_coverage.get("val", 0),
        participant_counts.get("val", 0),
        participant_coverage.get("test", 0),
        participant_counts.get("test", 0),
    )

    return {
        "id_column": data_id_column,
        "transformed_by_split": transformed_by_split,
        "artifact": {
            "source_parquet": cov_cfg["parquet_path"],
            "source_metadata_path": cov_cfg["metadata_path"],
            "id_column": data_id_column,
            "selected_feature_levels": cov_cfg["selected_feature_levels"],
            "numeric_columns": cov_cfg["numeric_columns"],
            "categorical_columns": cov_cfg["categorical_columns"],
            "participant_counts": participant_counts,
            "participants_with_any_covariate": participant_coverage,
            "feature_dims": {
                "static_num": len(cov_cfg["numeric_columns"]),
                "static_cat": len(cov_cfg["categorical_columns"]),
                "static_num_missing": len(cov_cfg["numeric_columns"]),
            },
            "categorical_cardinalities": [
                len(preprocessor.categorical_maps[column]) + 1
                for column in preprocessor.categorical_columns
            ],
            "train_preprocessor": asdict(preprocessor),
        },
    }


def _attach_static_covariates(
    arrays: dict[str, np.ndarray],
    transformed: dict[str, np.ndarray],
    *,
    id_column: str,
) -> None:
    """Broadcast participant-level covariates onto each window sample."""
    feature_keys = ("static_num", "static_cat", "static_num_missing")
    meta = arrays.get("meta")
    if meta is None or "id" not in meta.columns:
        raise KeyError("Window metadata must include an 'id' column to attach static covariates.")

    window_ids = meta["id"].to_numpy()
    if len(window_ids) == 0:
        for key in feature_keys:
            feature_matrix = transformed[key]
            arrays[key] = np.empty((0, feature_matrix.shape[1]), dtype=feature_matrix.dtype)
        return

    transformed_ids = transformed[id_column]
    id_to_index = {_normalize_id_value(value): idx for idx, value in enumerate(transformed_ids.tolist())}
    normalized_window_ids = [_normalize_id_value(value) for value in window_ids.tolist()]
    missing_ids = sorted({value for value in normalized_window_ids if value not in id_to_index})
    if missing_ids:
        raise ValueError(
            "Static covariate attachment failed because some window participant IDs were not found "
            f"in the transformed covariate table: {missing_ids[:5]}"
        )

    window_indices = np.asarray([id_to_index[value] for value in normalized_window_ids], dtype=np.int64)
    for key in feature_keys:
        arrays[key] = transformed[key][window_indices]


def _normalize_id_value(value: Any) -> Any:
    """Convert numpy scalar IDs to plain Python values for stable dictionary lookup."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def split_ids(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Two-stage participant split → train / val / test ID arrays."""
    split_cfg = config["split"]
    data_cfg = config["data"]
    id_col = data_cfg["id_column"]
    all_ids = get_unique_ids(df, id_column=id_col)
    max_participants = data_cfg.get("max_participants")
    split_mode = _resolve_split_mode(split_cfg)
    precomputed_dir = split_cfg.get("precomputed_dir")

    if split_mode == "precomputed":
        if not precomputed_dir:
            raise ValueError("split.mode=precomputed requires split.precomputed_dir")
        if max_participants is not None:
            raise ValueError("data.max_participants is incompatible with split.precomputed_dir")

        loaded = load_precomputed_id_splits(precomputed_dir, id_column=id_col)
        _validate_loaded_split_ids(loaded, all_ids, id_column=id_col, split_dir=precomputed_dir)
        logger.info(
            "Using precomputed participant split from %s (mode=precomputed): train=%d, val=%d, test=%d",
            precomputed_dir,
            len(loaded["train"]),
            len(loaded["val"]),
            len(loaded["test"]),
        )
        return loaded
    if precomputed_dir:
        logger.info(
            "Ignoring split.precomputed_dir=%s because split.mode=%s",
            precomputed_dir,
            split_mode,
        )

    if isinstance(max_participants, (int, float)):
        max_participants = int(max_participants)
        if 0 < max_participants < len(all_ids):
            rng = np.random.default_rng(split_cfg["random_seed"])
            all_ids = np.sort(rng.choice(all_ids, size=max_participants, replace=False))
            logger.info("Using participant subset: %d IDs (max_participants=%d)", len(all_ids), max_participants)

    s1 = split_train_test_ids(
        all_ids,
        test_size=split_cfg["test_size"],
        random_seed=split_cfg["random_seed"],
    )
    trainval_ids, test_ids = s1["train_ids"], s1["test_ids"]

    s2 = split_train_test_ids(
        trainval_ids,
        test_size=split_cfg["val_size"],
        random_seed=split_cfg["random_seed"],
    )
    train_ids, val_ids = s2["train_ids"], s2["test_ids"]

    logger.info(
        "Split (mode=runtime): train=%d, val=%d, test=%d",
        len(train_ids), len(val_ids), len(test_ids),
    )
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _resolve_split_mode(split_cfg: dict[str, Any]) -> str:
    """Resolve split strategy from config while preserving backward compatibility."""
    configured = split_cfg.get("mode")
    if configured in (None, "", "null"):
        return "precomputed" if split_cfg.get("precomputed_dir") else "runtime"

    mode = str(configured).strip().lower()
    if mode not in {"runtime", "precomputed"}:
        raise ValueError(f"split.mode must be 'runtime' or 'precomputed', got '{configured}'")
    return mode


def _validate_loaded_split_ids(
    splits: dict[str, np.ndarray],
    all_ids: np.ndarray,
    id_column: str,
    split_dir: str,
) -> None:
    """Validate that a loaded precomputed split matches the current dataframe."""
    all_id_set = set(np.asarray(all_ids).tolist())
    split_names = ("train", "val", "test")

    for split_name in split_names:
        ids = set(np.asarray(splits[split_name]).tolist())
        missing = ids - all_id_set
        if missing:
            raise ValueError(
                f"Precomputed {split_name} IDs from {split_dir} are not present in the dataframe "
                f"for id column '{id_column}' (missing_count={len(missing)})"
            )

    for i, left in enumerate(split_names):
        left_ids = set(np.asarray(splits[left]).tolist())
        for right in split_names[i + 1 :]:
            overlap = left_ids & set(np.asarray(splits[right]).tolist())
            if overlap:
                raise ValueError(
                    f"Precomputed split overlap detected between '{left}' and '{right}' "
                    f"in {split_dir} (overlap_count={len(overlap)})"
                )


def window_split(
    df: pd.DataFrame,
    ids: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Create windows for a set of participant IDs."""
    data_cfg = config["data"]
    win_cfg = config["windowing"]
    seq_len = win_cfg["seq_len"]
    stride = max(1, int(seq_len * win_cfg["stride_ratio"]))

    return create_windows_for_ids(
        df=df,
        participant_ids=ids,
        feature_columns=data_cfg["feature_columns"],
        target_column=data_cfg["target_column"],
        seq_len=seq_len,
        stride=stride,
        id_column=data_cfg["id_column"],
        target_mode=win_cfg["target_mode"],
        min_attention_ratio=win_cfg["min_attention_ratio"],
    )


def unpack_arrays(result: dict[str, Any]) -> dict[str, np.ndarray]:
    """Unpack windowed X array into separate model inputs."""
    X = result["X"]  # [N, T, 4]
    return {
        "intensity": X[:, :, 0],
        "hour_idx": X[:, :, 1].astype(np.int64),
        "day_idx": (X[:, :, 2] - 1).astype(np.int64),  # 1-7 → 0-6
        "mask": X[:, :, 3],
        "targets": result["y"],
        "meta": result["meta"],
    }


def build_dataloader(
    arrays: dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """Build a DataLoader from unpacked arrays."""
    has_any_static = any(key in arrays for key in ("static_num", "static_cat", "static_num_missing"))
    has_all_static = all(key in arrays for key in ("static_num", "static_cat", "static_num_missing"))
    if has_any_static and not has_all_static:
        raise ValueError("Static covariate arrays must include static_num, static_cat, and static_num_missing together.")

    if has_all_static:
        ds = FitbitSequenceWithCovariatesDataset(
            intensity=arrays["intensity"],
            hour_idx=arrays["hour_idx"],
            day_idx=arrays["day_idx"],
            mask=arrays["mask"],
            targets=arrays["targets"],
            static_num=arrays["static_num"],
            static_cat=arrays["static_cat"],
            static_num_missing=arrays["static_num_missing"],
        )
    else:
        ds = FitbitSequenceDataset(
            intensity=arrays["intensity"],
            hour_idx=arrays["hour_idx"],
            day_idx=arrays["day_idx"],
            mask=arrays["mask"],
            targets=arrays["targets"],
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def build_all_dataloaders(
    df: pd.DataFrame,
    id_splits: dict[str, np.ndarray],
    config: dict[str, Any],
    device_is_cuda: bool = False,
) -> dict[str, Any]:
    """Window each split and create DataLoaders. Returns loaders + metadata."""
    train_cfg = config["training"]
    batch_size = train_cfg["batch_size"]
    eval_batch_size = int(train_cfg.get("eval_batch_size", 128))
    num_workers = train_cfg["num_workers"]
    pin_memory = device_is_cuda
    static_covariates = _prepare_static_covariates(df, id_splits, config)

    loaders: dict[str, DataLoader] = {}
    all_arrays: dict[str, dict[str, np.ndarray]] = {}
    for split_name, ids in id_splits.items():
        result = window_split(df, ids, config)
        arrays = unpack_arrays(result)
        if static_covariates is not None:
            _attach_static_covariates(
                arrays,
                static_covariates["transformed_by_split"][split_name],
                id_column=static_covariates["id_column"],
            )
        all_arrays[split_name] = arrays

    if config["data"].get("normalize_intensity", False):
        mean, std, n_valid = normalize_intensity_with_train_stats(all_arrays)
        logger.info(
            "Intensity z-score applied (train stats): mean=%.6f std=%.6f valid_points=%d",
            mean, std, n_valid,
        )

    for split_name, arrays in all_arrays.items():
        is_train = split_name == "train"
        train_drop_last = is_train and len(arrays["targets"]) >= batch_size
        loaders[split_name] = build_dataloader(
            arrays=arrays,
            batch_size=batch_size if is_train else eval_batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=train_drop_last,
        )
        logger.info(
            "%s: %d windows, %d batches",
            split_name, len(arrays["targets"]), len(loaders[split_name]),
        )

    artifacts: dict[str, Any] = {"target_stats": build_target_stats(all_arrays)}
    if static_covariates is not None:
        artifacts["covariates"] = static_covariates["artifact"]

    return {"loaders": loaders, "arrays": all_arrays, "artifacts": artifacts}


def build_eval_dataloaders(
    arrays_by_split: dict[str, dict[str, np.ndarray]],
    config: dict[str, Any],
    device_is_cuda: bool = False,
) -> dict[str, DataLoader]:
    """Create deterministic loaders for evaluation/plotting across splits."""
    train_cfg = config["training"]
    num_workers = train_cfg["num_workers"]
    eval_batch_size = int(train_cfg.get("eval_batch_size", 128))
    pin_memory = device_is_cuda

    eval_loaders: dict[str, DataLoader] = {}
    for split_name, arrays in arrays_by_split.items():
        eval_loaders[split_name] = build_dataloader(
            arrays=arrays,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
    return eval_loaders


def normalize_intensity_with_train_stats(
    arrays_by_split: dict[str, dict[str, np.ndarray]],
) -> tuple[float, float, int]:
    """Apply train-only z-score normalization to intensity for all splits."""
    train_arrays = arrays_by_split["train"]
    train_x = train_arrays["intensity"]
    train_mask = train_arrays["mask"]

    valid = train_mask > 0.0
    if np.any(valid):
        values = train_x[valid]
    else:
        values = train_x.reshape(-1)

    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 1e-8:
        std = 1.0

    for arrays in arrays_by_split.values():
        arrays["intensity"] = ((arrays["intensity"] - mean) / std).astype(np.float32)

    return mean, std, int(values.size)


def save_data_artifacts(artifacts: dict[str, Any], output_dir: str | Path) -> list[Path]:
    """Persist any split-fitted data preprocessing artifacts alongside an experiment run."""
    if not artifacts:
        return []

    artifact_dir = Path(output_dir) / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    covariate_artifact = artifacts.get("covariates")
    if covariate_artifact is not None:
        covariate_path = artifact_dir / "static_covariates.yaml"
        covariate_path.write_text(
            yaml.safe_dump(covariate_artifact, sort_keys=False),
            encoding="utf-8",
        )
        written_paths.append(covariate_path)

    target_artifact = artifacts.get("target_stats")
    if target_artifact is not None:
        target_path = artifact_dir / "target_stats.yaml"
        target_path.write_text(
            yaml.safe_dump(target_artifact, sort_keys=False),
            encoding="utf-8",
        )
        written_paths.append(target_path)

    return written_paths


def apply_data_artifacts_to_config(
    config: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Inject data-derived model dimensions into config when required by a model type."""
    hydrated = copy.deepcopy(config)
    task_cfg = hydrated.get("task")
    target_artifact = artifacts.get("target_stats")
    if isinstance(task_cfg, dict) and str(task_cfg.get("type", "")).lower() in {"binary_classification", "binary", "classification"}:
        if target_artifact is not None:
            train_stats = target_artifact.get("train", {})
            pos_weight = train_stats.get("pos_weight")
            if pos_weight is not None:
                task_cfg.setdefault("pos_weight", float(pos_weight))
                hydrated["task"] = task_cfg

    model_cfg = hydrated.get("model", {})
    model_type = str(model_cfg.get("type", "gru")).lower()
    if model_type not in {"gru_covariates", "gru_covariates_binary", "transformer_covariates_binary"}:
        return hydrated

    covariate_artifact = artifacts.get("covariates")
    if covariate_artifact is None:
        raise ValueError(
            "model.type in {'gru_covariates', 'gru_covariates_binary', 'transformer_covariates_binary'} requires "
            "data.covariates.enabled=true and prepared covariate artifacts."
        )

    feature_dims = covariate_artifact["feature_dims"]
    model_cfg["num_numeric_features"] = int(feature_dims["static_num"])
    model_cfg["categorical_cardinalities"] = [
        int(value) for value in covariate_artifact.get("categorical_cardinalities", [])
    ]
    hydrated["model"] = model_cfg
    return hydrated


def build_target_stats(
    arrays_by_split: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, float | int]]:
    """Summarize target distribution for each split."""
    stats: dict[str, dict[str, float | int]] = {}
    for split_name, arrays in arrays_by_split.items():
        targets = np.asarray(arrays["targets"]).reshape(-1)
        entry: dict[str, float | int] = {
            "sample_count": int(targets.size),
            "target_min": float(np.min(targets)) if targets.size > 0 else float("nan"),
            "target_max": float(np.max(targets)) if targets.size > 0 else float("nan"),
            "target_mean": float(np.mean(targets)) if targets.size > 0 else float("nan"),
        }

        unique = set(np.unique(targets).tolist()) if targets.size > 0 else set()
        if unique.issubset({0.0, 1.0}):
            positive_count = int(np.sum(targets >= 0.5))
            negative_count = int(np.sum(targets < 0.5))
            entry.update(
                {
                    "positive_count": positive_count,
                    "negative_count": negative_count,
                    "positive_rate": float(positive_count / targets.size) if targets.size > 0 else float("nan"),
                }
            )
            if positive_count > 0:
                entry["pos_weight"] = float(negative_count / positive_count)
        stats[split_name] = entry

    return stats
