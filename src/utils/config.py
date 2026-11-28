"""Lightweight config helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = _load_raw_yaml(path)
    merged = _apply_anchor_inheritance(raw, config_path=path)
    return _resolve_experiment_references(merged, config_path=path)


def resolve_config(raw: dict[str, Any], trial: Any = None, _prefix: str = "") -> dict[str, Any]:
    """Walk the config tree and resolve each leaf.

    For leaves that are dicts with a ``default`` key:
      - If *trial* is ``None`` (single run) → return ``default``.
      - If *trial* is an Optuna ``Trial`` and a ``search`` key exists →
        call the matching ``trial.suggest_*`` method.

    Plain scalars / lists are returned as-is.  The output has the same
    shape as the input but with no ``search`` keys — ready to save as a
    reproducible ``config.yaml``.
    """
    resolved: dict[str, Any] = {}
    for key, value in raw.items():
        full_key = f"{_prefix}.{key}" if _prefix else key

        if isinstance(value, dict):
            if "default" in value:
                resolved[key] = _resolve_leaf(full_key, value, trial)
            else:
                resolved[key] = resolve_config(value, trial, _prefix=full_key)
        else:
            resolved[key] = copy.deepcopy(value) if isinstance(value, list) else value

    return resolved


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dot-separated CLI overrides like ``model.hidden_size=256``."""
    config = copy.deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be key=value, got: {override}")
        key_path, raw_value = override.split("=", 1)
        keys = key_path.split(".")
        d = config
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = _parse_scalar(raw_value)
    return config


def save_resolved_config(config: dict[str, Any], path: str | Path) -> None:
    """Save a resolved (no ``search`` keys) config to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _resolve_leaf(full_key: str, node: dict[str, Any], trial: Any) -> Any:
    """Resolve a single {default, search?} node."""
    if trial is None or "search" not in node:
        return node["default"]

    search = node["search"]
    stype = search["type"]

    if stype == "categorical":
        return trial.suggest_categorical(full_key, search["choices"])
    if stype == "int":
        return trial.suggest_int(
            full_key, search["low"], search["high"],
            step=search.get("step", 1),
            log=search.get("log", False),
        )
    if stype == "float":
        kwargs: dict[str, Any] = {"name": full_key, "low": search["low"], "high": search["high"]}
        if "step" in search:
            kwargs["step"] = search["step"]
        if search.get("log", False):
            kwargs["log"] = True
        return trial.suggest_float(**kwargs)

    raise ValueError(f"Unknown search type '{stype}' for key '{full_key}'")


def _parse_scalar(value: str) -> int | float | bool | str:
    """Best-effort cast of a CLI string to a Python scalar."""
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _load_raw_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _apply_anchor_inheritance(raw: dict[str, Any], *, config_path: Path) -> dict[str, Any]:
    experiment_cfg = raw.get("experiment")
    if not isinstance(experiment_cfg, dict):
        return raw

    inherit_cfg = experiment_cfg.get("inherit_from_anchor")
    if inherit_cfg in (None, False):
        return raw
    if inherit_cfg is True:
        inherit_cfg = {}
    if not isinstance(inherit_cfg, dict):
        raise ValueError("experiment.inherit_from_anchor must be a mapping or boolean.")

    init_checkpoint = experiment_cfg.get("init_checkpoint")
    if init_checkpoint in (None, "", "null"):
        raise ValueError("experiment.inherit_from_anchor requires experiment.init_checkpoint.")

    anchor_config_ref = inherit_cfg.get("config_path", "auto")
    if anchor_config_ref in (None, "", "auto"):
        checkpoint_path = _resolve_reference_path(init_checkpoint, config_path=config_path)
        anchor_config_path = checkpoint_path.parent.parent / "config.yaml"
    else:
        anchor_config_path = _resolve_reference_path(anchor_config_ref, config_path=config_path)

    if not anchor_config_path.exists():
        raise FileNotFoundError(f"Anchor config not found: {anchor_config_path}")

    source_raw = _load_raw_yaml(anchor_config_path)
    source = resolve_config(source_raw, trial=None)
    merged = copy.deepcopy(raw)

    if inherit_cfg.get("windowing", False):
        _inherit_mapping_section(
            merged=merged,
            source=source,
            section="windowing",
            context=f"{config_path}: experiment.inherit_from_anchor.windowing",
        )

    model_keys = [str(key) for key in inherit_cfg.get("model_keys", [])]
    if model_keys:
        _inherit_mapping_keys(
            merged=merged,
            source=source,
            section="model",
            keys=model_keys,
            context=f"{config_path}: experiment.inherit_from_anchor.model_keys",
        )

    data_keys = _default_anchor_data_keys(merged=merged, source=source, inherit_cfg=inherit_cfg)
    if data_keys:
        _inherit_mapping_keys(
            merged=merged,
            source=source,
            section="data",
            keys=data_keys,
            context=f"{config_path}: experiment.inherit_from_anchor.data_keys",
        )

    return merged


def _resolve_experiment_references(raw: dict[str, Any], *, config_path: Path) -> dict[str, Any]:
    resolved = copy.deepcopy(raw)
    experiment_cfg = resolved.get("experiment")
    if not isinstance(experiment_cfg, dict):
        return resolved

    checkpoint_ref = experiment_cfg.get("init_checkpoint")
    if checkpoint_ref not in (None, "", "null"):
        experiment_cfg["init_checkpoint"] = str(
            _resolve_reference_path(str(checkpoint_ref), config_path=config_path)
        )

    return resolved


def _default_anchor_data_keys(
    *,
    merged: dict[str, Any],
    source: dict[str, Any],
    inherit_cfg: dict[str, Any],
) -> list[str]:
    if "data_keys" in inherit_cfg:
        return [str(key) for key in inherit_cfg.get("data_keys", [])]

    model_cfg = merged.get("model")
    if not isinstance(model_cfg, dict):
        return []
    if str(model_cfg.get("type", "")).lower() not in {
        "gru_covariates",
        "gru_covariates_binary",
        "transformer_covariates_binary",
    }:
        return []

    if not isinstance(merged.get("data"), dict) or not isinstance(source.get("data"), dict):
        return []

    # Warm-started covariate runs should keep the wearable input contract identical
    # to the anchor, or the checkpoint reuse becomes semantically invalid.
    return ["feature_columns", "normalize_intensity"]


def _resolve_reference_path(reference: str | Path, *, config_path: Path) -> Path:
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate.resolve()

    for base in (config_path.parent, Path.cwd()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (Path.cwd() / candidate).resolve()


def _inherit_mapping_section(
    *,
    merged: dict[str, Any],
    source: dict[str, Any],
    section: str,
    context: str,
) -> None:
    source_section = source.get(section)
    if not isinstance(source_section, dict):
        raise ValueError(f"{context} could not find mapping section '{section}' in anchor config.")

    target_section = merged.get(section)
    if target_section is None:
        target_section = {}
        merged[section] = target_section
    if not isinstance(target_section, dict):
        raise ValueError(f"{context} expected '{section}' to be a mapping when present.")

    for key, value in source_section.items():
        if key in target_section:
            if target_section[key] != value:
                raise ValueError(
                    f"{context} conflict for {section}.{key}: "
                    f"target={target_section[key]!r} anchor={value!r}"
                )
            continue
        target_section[key] = copy.deepcopy(value)


def _inherit_mapping_keys(
    *,
    merged: dict[str, Any],
    source: dict[str, Any],
    section: str,
    keys: list[str],
    context: str,
) -> None:
    source_section = source.get(section)
    if not isinstance(source_section, dict):
        raise ValueError(f"{context} could not find mapping section '{section}' in anchor config.")

    target_section = merged.get(section)
    if target_section is None:
        target_section = {}
        merged[section] = target_section
    if not isinstance(target_section, dict):
        raise ValueError(f"{context} expected '{section}' to be a mapping when present.")

    for key in keys:
        if key not in source_section:
            raise ValueError(f"{context} could not find {section}.{key} in anchor config.")
        value = source_section[key]
        if key in target_section:
            if target_section[key] != value:
                raise ValueError(
                    f"{context} conflict for {section}.{key}: "
                    f"target={target_section[key]!r} anchor={value!r}"
                )
            continue
        target_section[key] = copy.deepcopy(value)
