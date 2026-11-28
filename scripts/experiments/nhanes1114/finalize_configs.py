"""Fill the NHANES 2011-2014 GRU configs from tuning winners.

backbone : copy the activity-only winner's backbone (seq_len, stride_ratio, hidden_size, num_layers,
           dropout, hour_emb_dim, day_emb_dim) into the four covariate tuning configs. As in 2003-2006,
           these values stay fixed and only the covariate/fusion head is tuned.
cv-study : write the 5-fold CV study config that points at each model's winner_refit_trainval/config.yaml.

Usage (from the repository root):
    python scripts/experiments/nhanes1114/finalize_configs.py backbone --winner-config <run>/winner_refit_trainval/config.yaml
    python scripts/experiments/nhanes1114/finalize_configs.py cv-study --model gru_fitbit_only=<run dir> ...
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG_DIR = ROOT / "configs" / "experiments" / "gru_mortstat_covariates"
CV_CONFIG = ROOT / "configs" / "experiments" / "mortstat_cv" / "gru_primary_60m_1114.yaml"
COVARIATE_CONFIGS = [
    "age_only_latefusion_scratch_60m_1114.yaml",
    "age_only_residual_fusion_scratch_60m_1114.yaml",
    "level1_latefusion_scratch_60m_1114.yaml",
    "level1_residual_fusion_scratch_60m_1114.yaml",
]
BACKBONE_KEYS = {
    "windowing": ["seq_len", "stride_ratio"],
    "model": ["hidden_size", "num_layers", "dropout", "hour_emb_dim", "day_emb_dim"],
}
MODEL_IDS = [
    "gru_fitbit_only",
    "gru_age_only_latefusion",
    "gru_age_only_residual",
    "gru_level1_latefusion",
    "gru_level1_residual",
]


def _set_scalar(text: str, section: str, key: str, value: object, path: Path) -> str:
    """Replace `  key: <scalar>` inside a top-level section, keeping comments and layout."""
    block = re.search(rf"^{section}:\n((?:[ #].*\n|\n)*)", text, flags=re.MULTILINE)
    if block is None:
        raise KeyError(f"{path}: section '{section}' not found")
    body = block.group(1)
    pattern = re.compile(rf"^(  {key}:)[ \t]*[^\n{{]*$", flags=re.MULTILINE)
    if len(pattern.findall(body)) != 1:
        raise ValueError(f"{path}: expected exactly one scalar '{section}.{key}'")
    new_body = pattern.sub(lambda m: f"{m.group(1)} {value}", body)
    return text[: block.start(1)] + new_body + text[block.end(1) :]


def apply_backbone(winner_config: Path) -> None:
    winner = yaml.safe_load(winner_config.read_text(encoding="utf-8"))
    values = {(section, key): winner[section][key] for section, keys in BACKBONE_KEYS.items() for key in keys}
    print(f"Activity-only winner backbone from {winner_config}:")
    for (section, key), value in values.items():
        print(f"  {section}.{key} = {value}")
    for name in COVARIATE_CONFIGS:
        path = CFG_DIR / name
        text = path.read_text(encoding="utf-8")
        for (section, key), value in values.items():
            text = _set_scalar(text, section, key, value, path)
        loaded = yaml.safe_load(text)
        for (section, key), value in values.items():
            assert loaded[section][key] == value, (path, section, key)
        path.write_text(text, encoding="utf-8")
        print(f"Updated {path.relative_to(ROOT)}")


def write_cv_study(pairs: list[str], output: Path) -> None:
    sources: dict[str, str] = {}
    for pair in pairs:
        model_id, _, run_dir = pair.partition("=")
        if model_id not in MODEL_IDS:
            raise ValueError(f"Unknown model id '{model_id}'. Choose from {MODEL_IDS}.")
        config_path = Path(run_dir) / "winner_refit_trainval" / "config.yaml"
        if not (ROOT / config_path).exists() and not config_path.exists():
            raise FileNotFoundError(f"{config_path} not found; run tuning and the winner refit first.")
        sources[model_id] = config_path.as_posix()
    study = {
        "study": {
            "study_id": "mortality_cv_gru_primary_60m_1114",
            "task": "mortality_60m",
            "n_folds": 5,
            "fold_root": "data/splits/mortstat_1114_60m_cv_seed42",
            "training_seed": 42,
            "analysis_template_path": "configs/analysis/motionage/winner_refit_binary_60m_no_clamp_1114.yaml",
            "official_feature_set": "motionage_accel",
        },
        "models": [
            {"model_id": model_id, "family": "gru", "source_config_path": sources[model_id]}
            for model_id in MODEL_IDS
            if model_id in sources
        ],
        "not_ready_models": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    print(f"Wrote {output} with models: {', '.join(sources)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("backbone")
    b.add_argument("--winner-config", type=Path, required=True,
                   help="<activity-only tuning run>/winner_refit_trainval/config.yaml")
    c = sub.add_parser("cv-study")
    c.add_argument("--model", action="append", required=True,
                   help="model_id=<tuning run dir>, e.g. gru_fitbit_only=experiments/nhanes1114/gru_mortstat_60m/scratch_tuning/<run>")
    c.add_argument("--output", type=Path, default=CV_CONFIG)
    args = parser.parse_args()
    if args.command == "backbone":
        apply_backbone(args.winner_config)
    else:
        write_cv_study(args.model, args.output)


if __name__ == "__main__":
    sys.exit(main())
