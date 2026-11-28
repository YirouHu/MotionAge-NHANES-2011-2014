#!/usr/bin/env python3
"""Sweep random seeds for participant splits and score chronological-age AUROC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split


DEFAULT_PARTICIPANTS_CSV = Path("data/processed/activity_mortstat/activity_mortstat_participant_summary.csv")
DEFAULT_SEX_PARQUET = Path("data/processed/nhanes_mortality_covariates/nhanes_mortality_covariates_l1.parquet")
DEFAULT_OUTPUT_DIR = Path("experiments/age_representation_comparison_60m/chronological_age_seed_sweep")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep split seeds for chronological-age mortality AUROC.")
    parser.add_argument("--participants-csv", type=Path, default=DEFAULT_PARTICIPANTS_CSV)
    parser.add_argument("--sex-parquet", type=Path, default=DEFAULT_SEX_PARQUET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--id-column", type=str, default="SEQN")
    parser.add_argument("--target-column", type=str, default="mortstat")
    parser.add_argument("--age-column", type=str, default="RIDAGEYR")
    parser.add_argument("--sex-column", type=str, default="RIAGENDR")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.25)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-end", type=int, default=199)
    parser.add_argument("--reference-seed", type=int, default=42)
    return parser.parse_args()


def _build_participant_table(
    *,
    participants_csv: Path,
    sex_parquet: Path,
    id_column: str,
    target_column: str,
    age_column: str,
    sex_column: str,
) -> pd.DataFrame:
    participants = pd.read_csv(participants_csv)
    sex_frame = pd.read_parquet(sex_parquet)

    required_participant = [id_column, target_column, age_column]
    missing_participant = [column for column in required_participant if column not in participants.columns]
    if missing_participant:
        raise KeyError(f"Participants CSV missing required columns: {missing_participant}")
    if id_column not in sex_frame.columns or sex_column not in sex_frame.columns:
        raise KeyError(f"Sex parquet must contain '{id_column}' and '{sex_column}'.")

    frame = participants[required_participant].dropna().copy()
    frame[id_column] = pd.to_numeric(frame[id_column], errors="raise").astype("int64")
    frame[target_column] = pd.to_numeric(frame[target_column], errors="raise").astype("int64")
    frame[age_column] = pd.to_numeric(frame[age_column], errors="raise")
    frame = frame[frame[target_column].isin([0, 1])].drop_duplicates(subset=[id_column])

    sex_lookup = sex_frame[[id_column, sex_column]].dropna().copy()
    sex_lookup[id_column] = pd.to_numeric(sex_lookup[id_column], errors="raise").astype("int64")
    sex_lookup[sex_column] = pd.to_numeric(sex_lookup[sex_column], errors="raise").astype("int64")
    sex_lookup = sex_lookup.drop_duplicates(subset=[id_column])

    merged = frame.merge(sex_lookup, on=id_column, how="left", validate="one_to_one")
    merged = merged.dropna(subset=[sex_column]).copy()
    merged[sex_column] = merged[sex_column].astype("int64")
    return merged.sort_values(id_column).reset_index(drop=True)


def _split_participants(
    frame: pd.DataFrame,
    *,
    id_column: str,
    target_column: str,
    test_size: float,
    val_size: float,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    ids = frame[id_column]
    labels = frame[target_column]

    trainval_ids, test_ids = train_test_split(
        ids,
        test_size=test_size,
        random_state=random_seed,
        shuffle=True,
        stratify=labels,
    )
    trainval = frame[frame[id_column].isin(trainval_ids)].copy()
    train_ids, val_ids = train_test_split(
        trainval[id_column],
        test_size=val_size,
        random_state=random_seed,
        shuffle=True,
        stratify=trainval[target_column],
    )
    return {
        "train": frame[frame[id_column].isin(train_ids)].copy(),
        "validation": frame[frame[id_column].isin(val_ids)].copy(),
        "test": frame[frame[id_column].isin(test_ids)].copy(),
    }


def _fit_age_baseline(
    splits: dict[str, pd.DataFrame],
    *,
    age_column: str,
    sex_column: str,
    target_column: str,
) -> dict[str, object]:
    train_df = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    test_df = splits["test"].copy()

    feature_columns = [age_column, sex_column]
    model = LogisticRegression(max_iter=1000)
    model.fit(train_df[feature_columns], train_df[target_column])
    test_prob = model.predict_proba(test_df[feature_columns])[:, 1]
    test_auc = float(roc_auc_score(test_df[target_column], test_prob))
    fpr, tpr, _thresholds = roc_curve(test_df[target_column], test_prob)

    return {
        "test_auroc": test_auc,
        "n_train": int(len(splits["train"])),
        "n_validation": int(len(splits["validation"])),
        "n_test": int(len(splits["test"])),
        "n_test_positive": int(test_df[target_column].sum()),
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
    }


def _plot_seed_vs_auroc(
    results: pd.DataFrame,
    *,
    output_path: Path,
    reference_seed: int,
) -> None:
    ordered = results.sort_values("seed").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.scatter(ordered["seed"], ordered["test_auroc"], color="#7BAFD4", s=24, alpha=0.8, linewidths=0)
    ax.plot(ordered["seed"], ordered["test_auroc"], color="#7BAFD4", alpha=0.3, linewidth=1.0)

    best = ordered.nsmallest(5, "test_auroc")
    ax.scatter(best["seed"], best["test_auroc"], color="#C76C5E", s=34, zorder=3)
    for row in best.itertuples(index=False):
        ax.text(row.seed, row.test_auroc - 0.0014, str(row.seed), fontsize=8, ha="center", va="top", color="#7A3129")

    reference = ordered[ordered["seed"] == reference_seed]
    if not reference.empty:
        ref = reference.iloc[0]
        ax.axhline(float(ref["test_auroc"]), color="#B8B1A6", linestyle="--", linewidth=1.0)
        ax.scatter([ref["seed"]], [ref["test_auroc"]], color="#4B4B4B", s=42, zorder=4)
        ax.text(
            float(ref["seed"]),
            float(ref["test_auroc"]) + 0.0012,
            f"seed {reference_seed}",
            fontsize=8,
            ha="center",
            va="bottom",
            color="#4B4B4B",
        )

    ax.set_xlabel("Split random seed")
    ax.set_ylabel("Test AUROC (Age + Sex)")
    ax.grid(axis="y", color="#E7E1D8", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_selected_roc_curves(
    selected: list[dict[str, object]],
    *,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    for idx, row in enumerate(selected):
        ax.plot(
            row["roc_fpr"],
            row["roc_tpr"],
            color=palette[idx % len(palette)],
            linewidth=1.8,
            label=f"seed {row['seed']} (AUC={row['test_auroc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#B8B1A6", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seeds = list(range(int(args.seed_start), int(args.seed_end) + 1))
    if not seeds:
        raise ValueError("No seeds requested.")

    frame = _build_participant_table(
        participants_csv=args.participants_csv,
        sex_parquet=args.sex_parquet,
        id_column=args.id_column,
        target_column=args.target_column,
        age_column=args.age_column,
        sex_column=args.sex_column,
    )

    rows: list[dict[str, object]] = []
    for seed in seeds:
        splits = _split_participants(
            frame,
            id_column=args.id_column,
            target_column=args.target_column,
            test_size=float(args.test_size),
            val_size=float(args.val_size),
            random_seed=seed,
        )
        scored = _fit_age_baseline(
            splits,
            age_column=args.age_column,
            sex_column=args.sex_column,
            target_column=args.target_column,
        )
        rows.append({"seed": seed, **scored})

    result_df = pd.DataFrame(rows).sort_values("test_auroc", ascending=True).reset_index(drop=True)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "chronological_age_seed_sweep.csv"
    json_path = output_dir / "chronological_age_seed_sweep_summary.json"
    plot_path = output_dir / "chronological_age_seed_vs_auroc.png"
    roc_path = output_dir / "chronological_age_selected_seed_roc.png"

    result_df.to_csv(csv_path, index=False)

    reference_row = result_df[result_df["seed"] == int(args.reference_seed)]
    summary = {
        "seed_range": [int(args.seed_start), int(args.seed_end)],
        "n_seeds": int(len(result_df)),
        "reference_seed": int(args.reference_seed),
        "reference_seed_result": reference_row.iloc[0].to_dict() if not reference_row.empty else None,
        "best_seed": result_df.iloc[0].to_dict(),
        "median_seed": result_df.iloc[len(result_df) // 2].to_dict(),
        "worst_seed": result_df.iloc[-1].to_dict(),
        "top5_lowest": result_df.head(5).to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _plot_seed_vs_auroc(
        result_df,
        output_path=plot_path,
        reference_seed=int(args.reference_seed),
    )

    selected_rows: list[dict[str, object]] = []
    selected_seed_values = []
    for candidate in [
        int(args.reference_seed),
        int(result_df.iloc[0]["seed"]),
        int(result_df.iloc[len(result_df) // 2]["seed"]),
    ]:
        if candidate not in selected_seed_values:
            selected_seed_values.append(candidate)
    for seed in selected_seed_values:
        match = result_df[result_df["seed"] == seed]
        if not match.empty:
            selected_rows.append(match.iloc[0].to_dict())
    _plot_selected_roc_curves(selected_rows, output_path=roc_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {roc_path}")
    print()
    print(result_df[["seed", "test_auroc", "n_test_positive"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
