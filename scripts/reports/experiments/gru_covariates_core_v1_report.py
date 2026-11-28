"""Generate a study-level HTML report for the GRU covariates core study."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

REPORT_ID = "gru_covariates_core_v1_report"
REPORT_TITLE = "ChronoSense GRU Covariates Core V1 Study Report"
REPORT_SCOPE = "Core study comparing late fusion, residual fusion, warm starts, and expanded NHANES covariate bundles."
DEFAULT_STUDY_DIR = "experiments/gru_covariates/core_v1"
DEFAULT_OUTPUT_FILENAME = "gru_covariates_core_v1_study_report.html"
STUDY_MANIFEST_FILENAMES = ("study_manifest.json", "step11_manifest.json")
STUDY_SUMMARY_FILENAMES = ("study_summary.csv", "step11_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the GRU covariates core-v1 study report.")
    parser.add_argument(
        "--study-dir",
        type=str,
        default=DEFAULT_STUDY_DIR,
        help="Study directory containing study_manifest.json (legacy step11_manifest.json also accepted).",
    )
    parser.add_argument("--output", type=str, default=None, help="Output HTML path.")
    return parser.parse_args()


def first_existing_path(base_dir: Path, filenames: tuple[str, ...]) -> Path:
    for filename in filenames:
        candidate = base_dir / filename
        if candidate.exists():
            return candidate
    return base_dir / filenames[0]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(read_text(path))


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(read_text(path))


def img_file_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def save_fig_and_encode(fig: plt.Figure, path: Path, dpi: int = 150) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def fmt_num(value: Any, digits: int = 3) -> str:
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return "N/A"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def fmt_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


def load_study_manifest(study_dir: Path) -> dict[str, Any]:
    manifest_path = first_existing_path(study_dir, STUDY_MANIFEST_FILENAMES)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing study manifest: {manifest_path}")
    return load_json(manifest_path)


def completed_variants(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    variants = [variant for variant in manifest.get("variants", []) if variant.get("status") == "completed" and variant.get("scorecard")]
    return sorted(variants, key=lambda item: int(item.get("order", 0)))


def load_training_histories(variants: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}
    for variant in variants:
        run_dir = Path(str(variant["output_dir"]))
        path = run_dir / "metrics" / "training_log.csv"
        histories[variant["variant_id"]] = pd.read_csv(path)
    return histories


def build_leaderboard_rows(variants: list[dict[str, Any]], baseline_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    baseline_test = baseline_metrics["test"]
    rows: list[dict[str, Any]] = [
        {
            "variant_id": "gru_anchor_trial_15",
            "label": "Wearable-only GRU anchor (trial_15)",
            "order": 0,
            "prediction_mode": "baseline",
            "warmstart": False,
            "feature_levels": "wearable_only",
            "numeric_features": 0,
            "categorical_features": 0,
            "val_mae": float(baseline_metrics["val"]["mae"]),
            "test_mae": float(baseline_test["mae"]),
            "val_r2": float(baseline_metrics["val"]["r2"]),
            "test_r2": float(baseline_test["r2"]),
            "test_c_index": float(baseline_test["c_index"]),
            "delta_vs_anchor_test_mae": 0.0,
            "delta_vs_anchor_test_r2": 0.0,
            "delta_vs_anchor_test_c_index": 0.0,
            "best_epoch": None,
            "epochs_trained": None,
            "duration_min": None,
            "status": "baseline",
            "run_dir": str(REPO_ROOT / "experiments/gru_age/tuning/trial_15"),
        }
    ]

    for variant in variants:
        covariates = variant["covariates"]
        score = variant["scorecard"]
        rows.append(
            {
                "variant_id": variant["variant_id"],
                "label": variant["label"],
                "order": int(variant["order"]),
                "prediction_mode": variant["experiment"]["prediction_mode"],
                "warmstart": bool(variant["experiment"]["warmstart"]),
                "feature_levels": json.dumps(covariates.get("selected_feature_levels")),
                "numeric_features": len(covariates.get("numeric_columns", [])),
                "categorical_features": len(covariates.get("categorical_columns", [])),
                "val_mae": float(score["val_mae"]),
                "test_mae": float(score["test_mae"]),
                "val_r2": float(score["val_r2"]),
                "test_r2": float(score["test_r2"]),
                "test_c_index": float(score["test_c_index"]),
                "delta_vs_anchor_test_mae": float(score["test_mae"]) - float(baseline_test["mae"]),
                "delta_vs_anchor_test_r2": float(score["test_r2"]) - float(baseline_test["r2"]),
                "delta_vs_anchor_test_c_index": float(score["test_c_index"]) - float(baseline_test["c_index"]),
                "best_epoch": int(variant["training"]["best_epoch"]),
                "epochs_trained": int(variant["training"]["epochs_trained"]),
                "duration_min": variant.get("duration_min"),
                "status": variant["status"],
                "run_dir": variant.get("output_dir"),
            }
        )
    return rows


def write_csv_tables(report_dir: Path, leaderboard_df: pd.DataFrame, variants: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_df.to_csv(report_dir / "leaderboard.csv", index=False)

    variant_rows = []
    for variant in manifest.get("variants", []):
        row = {
            "variant_id": variant["variant_id"],
            "label": variant["label"],
            "status": variant["status"],
            "prediction_mode": variant["experiment"]["prediction_mode"],
            "warmstart": variant["experiment"]["warmstart"],
            "duration_min": variant.get("duration_min"),
            "output_dir": variant.get("output_dir"),
            "metadata_path": variant.get("covariates", {}).get("source_metadata_path"),
            "source_parquet": variant.get("covariates", {}).get("source_parquet"),
        }
        variant_rows.append(row)
    pd.DataFrame(variant_rows).to_csv(report_dir / "variant_matrix.csv", index=False)

    artifact_paths = manifest.get("artifact_paths", {})
    review_csv = artifact_paths.get("l3_review_csv")
    if review_csv:
        review_path = REPO_ROOT / review_csv
        if review_path.exists():
            review_df = pd.read_csv(review_path)
            selected = manifest.get("artifact_paths", {})
            metadata_path = artifact_paths.get("l3_filtered_metadata")
            selected_columns: list[str] = []
            if metadata_path:
                selected_columns = load_yaml(REPO_ROOT / metadata_path).get("selected_numeric_columns", [])
            filtered_df = review_df[review_df["name"].isin(selected_columns)].copy()
            filtered_df.to_csv(report_dir / "level3_selected_features.csv", index=False)


def build_test_metric_chart(leaderboard_df: pd.DataFrame, assets_dir: Path) -> str:
    plot_df = leaderboard_df.sort_values("test_mae").copy()
    labels = plot_df["label"].tolist()
    y_pos = list(range(len(plot_df)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    colors = ["#6c91bf" if label.startswith("Wearable-only") else "#0a6e8a" for label in labels]

    axes[0].barh(y_pos, plot_df["test_mae"], color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Test MAE")
    axes[0].set_xlabel("Years")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y_pos, plot_df["test_r2"], color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_title("Test R2")
    axes[1].grid(axis="x", alpha=0.25)

    axes[2].barh(y_pos, plot_df["test_c_index"], color=colors)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_title("Test C-index")
    axes[2].set_xlim(0.5, 0.9)
    axes[2].grid(axis="x", alpha=0.25)

    fig.suptitle("Test-set leaderboard", fontsize=15)
    fig.tight_layout()
    return save_fig_and_encode(fig, assets_dir / "test_metric_leaderboard.png")


def build_delta_chart(leaderboard_df: pd.DataFrame, assets_dir: Path) -> str:
    plot_df = leaderboard_df[leaderboard_df["variant_id"] != "gru_anchor_trial_15"].sort_values("order").copy()
    labels = plot_df["variant_id"].tolist()
    x = range(len(plot_df))
    colors = ["#ef476f" if value > 0 else "#2a9d8f" for value in plot_df["delta_vs_anchor_test_mae"]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].bar(x, plot_df["delta_vs_anchor_test_mae"], color=colors)
    axes[0].axhline(0.0, color="#333333", linewidth=1)
    axes[0].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[0].set_title("Delta test MAE vs anchor")
    axes[0].set_ylabel("Years")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, plot_df["delta_vs_anchor_test_r2"], color="#0a6e8a")
    axes[1].axhline(0.0, color="#333333", linewidth=1)
    axes[1].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[1].set_title("Delta test R2 vs anchor")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x, plot_df["delta_vs_anchor_test_c_index"], color="#fb8500")
    axes[2].axhline(0.0, color="#333333", linewidth=1)
    axes[2].set_xticks(list(x), labels, rotation=30, ha="right")
    axes[2].set_title("Delta test C-index vs anchor")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return save_fig_and_encode(fig, assets_dir / "delta_vs_anchor.png")


def build_training_overlay_chart(variants: list[dict[str, Any]], histories: dict[str, pd.DataFrame], assets_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    palette = ["#0a6e8a", "#fb8500", "#2a9d8f", "#6a4c93", "#ef476f"]

    for color, variant in zip(palette, variants):
        history = histories[variant["variant_id"]]
        label = variant["variant_id"]
        axes[0].plot(history["epoch"], history["val_mae"], label=label, color=color, linewidth=2)
        axes[1].plot(history["epoch"], history["val_r2"], label=label, color=color, linewidth=2)

    axes[0].set_title("Validation MAE across variants")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val MAE")
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Validation R2 across variants")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val R2")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    return save_fig_and_encode(fig, assets_dir / "training_overlay.png")


def build_generalization_chart(leaderboard_df: pd.DataFrame, assets_dir: Path) -> str:
    plot_df = leaderboard_df.sort_values("order").copy()
    labels = plot_df["variant_id"].tolist()
    x = list(range(len(plot_df)))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    axes[0].plot(x, plot_df["val_mae"], marker="o", linewidth=2, color="#fb8500", label="Val MAE")
    axes[0].plot(x, plot_df["test_mae"], marker="o", linewidth=2, color="#0a6e8a", label="Test MAE")
    axes[0].set_xticks(x, labels, rotation=30, ha="right")
    axes[0].set_title("Validation vs test MAE")
    axes[0].set_ylabel("Years")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    gap = plot_df["test_mae"] - plot_df["val_mae"]
    colors = ["#2a9d8f" if value <= 0 else "#ef476f" for value in gap]
    axes[1].bar(x, gap, color=colors)
    axes[1].axhline(0.0, color="#333333", linewidth=1)
    axes[1].set_xticks(x, labels, rotation=30, ha="right")
    axes[1].set_title("Generalization gap (test MAE - val MAE)")
    axes[1].set_ylabel("Years")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return save_fig_and_encode(fig, assets_dir / "generalization_gap.png")


def build_covariate_dim_chart(variants: list[dict[str, Any]], assets_dir: Path) -> str:
    labels = [variant["variant_id"] for variant in variants]
    numeric = [len(variant["covariates"].get("numeric_columns", [])) for variant in variants]
    categorical = [len(variant["covariates"].get("categorical_columns", [])) for variant in variants]
    x = list(range(len(variants)))

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(x, numeric, label="Numeric covariates", color="#0a6e8a")
    ax.bar(x, categorical, bottom=numeric, label="Categorical covariates", color="#fb8500")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Feature count")
    ax.set_title("Static covariate width by variant")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    return save_fig_and_encode(fig, assets_dir / "covariate_widths.png")


def build_level3_review_chart(manifest: dict[str, Any], assets_dir: Path) -> tuple[str, str]:
    artifact_paths = manifest.get("artifact_paths", {})
    review_csv = artifact_paths.get("l3_review_csv")
    metadata_path = artifact_paths.get("l3_filtered_metadata")
    if not review_csv or not metadata_path:
        return "", ""

    review_path = REPO_ROOT / review_csv
    metadata = load_yaml(REPO_ROOT / metadata_path)
    selected_features = set(metadata.get("selected_numeric_columns", []))
    if not review_path.exists():
        return "", ""

    review_df = pd.read_csv(review_path)
    review_df["selected"] = review_df["name"].isin(selected_features)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    non_selected = review_df[~review_df["selected"]]
    selected = review_df[review_df["selected"]]

    ax.scatter(
        non_selected["coverage"] * 100.0,
        non_selected["abs_spearman_age"],
        color="#9db4c0",
        alpha=0.55,
        s=45,
        label="Reviewed, not selected",
    )
    ax.scatter(
        selected["coverage"] * 100.0,
        selected["abs_spearman_age"],
        color="#ef476f",
        alpha=0.95,
        s=70,
        label="Selected filtered L3",
    )

    for _, row in selected.iterrows():
        ax.text(
            float(row["coverage"] * 100.0) + 0.3,
            float(row["abs_spearman_age"]) + 0.003,
            str(row["name"]),
            fontsize=8,
        )

    rules = metadata.get("filter_rules", {})
    ax.axvline(float(rules.get("min_coverage", 0.0)) * 100.0, color="#0a6e8a", linestyle="--", linewidth=1.2)
    ax.axhline(float(rules.get("min_abs_spearman", 0.0)), color="#fb8500", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Participant coverage (%)")
    ax.set_ylabel("|Spearman(age)|")
    ax.set_title("Filtered level-3 selection after missingness review")
    ax.grid(alpha=0.25)
    ax.legend()
    chart = save_fig_and_encode(fig, assets_dir / "level3_review.png")
    table_html = selected.sort_values(["abs_spearman_age", "coverage"], ascending=[False, False])[
        ["name", "coverage", "spearman_age", "file_location"]
    ].to_html(index=False, float_format=lambda v: f"{v:.3f}", classes="data-table")
    return chart, table_html


def build_monitor_rows(manifest: dict[str, Any]) -> str:
    rows = []
    for variant in sorted(manifest.get("variants", []), key=lambda item: int(item.get("order", 0))):
        missing = variant.get("missing_required_files", [])
        rows.append(
            "<tr>"
            f"<td>{variant['variant_id']}</td>"
            f"<td>{variant['status']}</td>"
            f"<td>{fmt_num(variant.get('duration_min'), 2)}</td>"
            f"<td>{'yes' if variant.get('artifacts_ok') else 'no'}</td>"
            f"<td>{', '.join(missing) if missing else 'all required files present'}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_leaderboard_table_rows(leaderboard_df: pd.DataFrame) -> str:
    rows = []
    for _, row in leaderboard_df.sort_values("test_mae").iterrows():
        rows.append(
            "<tr>"
            f"<td>{row['label']}</td>"
            f"<td>{row['prediction_mode']}</td>"
            f"<td>{'yes' if row['warmstart'] else 'no'}</td>"
            f"<td>{row['feature_levels']}</td>"
            f"<td>{int(row['numeric_features'])}</td>"
            f"<td>{int(row['categorical_features'])}</td>"
            f"<td>{fmt_num(row['val_mae'])}</td>"
            f"<td>{fmt_num(row['test_mae'])}</td>"
            f"<td>{fmt_num(row['test_r2'], 4)}</td>"
            f"<td>{fmt_num(row['test_c_index'], 4)}</td>"
            f"<td>{fmt_num(row['delta_vs_anchor_test_mae'])}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_findings(leaderboard_df: pd.DataFrame, variants: list[dict[str, Any]]) -> list[str]:
    findings: list[str] = []
    leaderboard = leaderboard_df.sort_values("test_mae").reset_index(drop=True)
    best_row = leaderboard.iloc[0]
    findings.append(
        f"Best test MAE in this study is {best_row['test_mae']:.3f} from {best_row['label']}."
    )

    covariate_only = leaderboard[leaderboard["variant_id"] != "gru_anchor_trial_15"]
    if not covariate_only.empty:
        best_cov = covariate_only.iloc[0]
        findings.append(
            f"Best covariate-aware variant is {best_cov['variant_id']} with delta vs anchor test MAE {best_cov['delta_vs_anchor_test_mae']:.3f} years."
        )

    late_fusion = covariate_only[covariate_only["prediction_mode"] == "late_fusion"]
    residual = covariate_only[covariate_only["prediction_mode"] == "residual"]
    if not late_fusion.empty and not residual.empty:
        findings.append(
            "Residual variants can be compared directly against the scratch late-fusion run because they share the same wearable backbone and level-1 static bundle."
        )

    warmstart_rows = covariate_only[covariate_only["warmstart"]]
    if not warmstart_rows.empty:
        best_warm = warmstart_rows.sort_values("test_mae").iloc[0]
        findings.append(
            f"Best warm-started run is {best_warm['variant_id']} with test MAE {best_warm['test_mae']:.3f} and test R2 {best_warm['test_r2']:.4f}."
        )

    level3_rows = [variant for variant in variants if variant["variant_id"] == "residual_lvl3_filtered_warmstart"]
    if level3_rows:
        feature_count = len(level3_rows[0]["covariates"].get("numeric_columns", []))
        findings.append(
            f"Filtered level-3 review retained {feature_count} numeric features after applying coverage and age-correlation thresholds."
        )
    return findings


def variant_gallery_html(variants: list[dict[str, Any]]) -> str:
    cards = []
    for variant in variants:
        run_dir = Path(str(variant["output_dir"]))
        metrics = variant["metrics"]
        covariates = variant["covariates"]
        plots = {
            "loss": img_file_to_base64(run_dir / "plots" / "loss_curves.png"),
            "scatter": img_file_to_base64(run_dir / "plots" / "scatter_test.png"),
            "residuals": img_file_to_base64(run_dir / "plots" / "residuals.png"),
            "errors": img_file_to_base64(run_dir / "plots" / "error_distribution.png"),
        }

        def img(tag: str, alt: str) -> str:
            data = plots[tag]
            if not data:
                return f'<div class="missing">Missing plot: {alt}</div>'
            return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

        cards.append(
            f"""
            <div class="variant-card">
              <h3>{variant['label']}</h3>
              <p><code>{variant['variant_id']}</code> | prediction_mode=<code>{variant['experiment']['prediction_mode']}</code> | warmstart=<code>{variant['experiment']['warmstart']}</code></p>
              <p>Feature levels: <code>{covariates.get('selected_feature_levels')}</code> | numeric={len(covariates.get('numeric_columns', []))} | categorical={len(covariates.get('categorical_columns', []))}</p>
              <table>
                <tr><th>Split</th><th>MAE</th><th>R2</th><th>C-index</th></tr>
                <tr><td>Train</td><td>{metrics['train']['mae']:.3f}</td><td>{metrics['train']['r2']:.4f}</td><td>{metrics['train'].get('c_index', float('nan')):.4f}</td></tr>
                <tr><td>Validation</td><td>{metrics['val']['mae']:.3f}</td><td>{metrics['val']['r2']:.4f}</td><td>{metrics['val'].get('c_index', float('nan')):.4f}</td></tr>
                <tr><td>Test</td><td>{metrics['test']['mae']:.3f}</td><td>{metrics['test']['r2']:.4f}</td><td>{metrics['test'].get('c_index', float('nan')):.4f}</td></tr>
              </table>
              <div class="row-2">
                <div>{img('loss', 'loss curves')}</div>
                <div>{img('scatter', 'test scatter')}</div>
              </div>
              <div class="row-2">
                <div>{img('residuals', 'test residuals')}</div>
                <div>{img('errors', 'test error distribution')}</div>
              </div>
            </div>
            """
        )
    return "".join(cards)


def build_html(
    *,
    study_dir: Path,
    manifest: dict[str, Any],
    leaderboard_df: pd.DataFrame,
    monitor_rows: str,
    charts: dict[str, str],
    leaderboard_rows: str,
    variant_cards: str,
    findings: list[str],
    level3_table_html: str,
) -> str:
    baseline = manifest["baseline_metrics"]["test"]
    findings_html = "".join(f"<li>{item}</li>" for item in findings)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def embed_img(key: str, alt: str) -> str:
        data = charts.get(key, "")
        if not data:
            return f'<div class="missing">Missing chart: {alt}</div>'
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" />'

    completed_count = int(sum(1 for variant in manifest.get("variants", []) if variant.get("status") == "completed"))
    total_count = int(len(manifest.get("variants", [])))
    best_covariate_row = leaderboard_df[leaderboard_df["variant_id"] != "gru_anchor_trial_15"].sort_values("test_mae").iloc[0]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{REPORT_TITLE}</title>
  <style>
    :root {{
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #13243a;
      --muted: #5b6f87;
      --accent: #0a6e8a;
      --accent2: #fb8500;
      --line: #dbe6ef;
      --good: #2a9d8f;
      --warn: #ef476f;
      --shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
      --radius: 14px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 20% 0%, #e8f3ff 0%, #f4f7fb 45%, #f6f8fc 100%);
      color: var(--text);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      line-height: 1.6;
    }}
    .hero {{
      background: linear-gradient(125deg, #0a6e8a, #1f5d8b 55%, #2a9d8f);
      color: white;
      padding: 40px 24px 32px;
    }}
    .hero-wrap {{
      max-width: 1180px;
      margin: 0 auto;
    }}
    .hero h1 {{
      margin: 0 0 8px 0;
      font-size: 2.05rem;
    }}
    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 20px 16px 40px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-top: -24px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 14px;
      box-shadow: var(--shadow);
    }}
    .kpi-number {{
      font-size: 1.55rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .kpi-label {{
      color: var(--muted);
      font-size: 0.86rem;
      margin-top: 2px;
    }}
    .section {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
      margin-top: 14px;
    }}
    h2 {{
      margin: 0 0 12px 0;
      font-size: 1.28rem;
      border-bottom: 2px solid #d9eef7;
      padding-bottom: 7px;
    }}
    h3 {{
      margin: 16px 0 10px 0;
      font-size: 1.04rem;
    }}
    .row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      align-items: start;
    }}
    .row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      align-items: start;
    }}
    img {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: white;
    }}
    .note {{
      background: #eef7fb;
      border-left: 4px solid var(--accent);
      padding: 10px 12px;
      border-radius: 8px;
      margin: 10px 0;
    }}
    .missing {{
      background: #fff2f2;
      border: 1px dashed #ff9696;
      border-radius: 8px;
      padding: 16px;
      color: #933;
      font-size: 0.9rem;
    }}
    .variant-card {{
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 16px;
      margin-top: 16px;
      background: linear-gradient(180deg, #ffffff 0%, #f9fcff 100%);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 0.92rem;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #edf6fb;
      font-weight: 700;
    }}
    code {{
      background: #eef3f8;
      border: 1px solid #dde6f0;
      border-radius: 6px;
      padding: 1px 5px;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
    }}
    @media (max-width: 980px) {{
      .row, .row-2 {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="hero">
    <div class="hero-wrap">
      <h1>{REPORT_TITLE}</h1>
      <p>Scope: {REPORT_SCOPE}</p>
      <p>Study directory: <code>{study_dir}</code> | Generated: {generated_at}</p>
    </div>
  </div>

  <div class="container">
    <div class="grid">
      <div class="card"><div class="kpi-number">{completed_count}/{total_count}</div><div class="kpi-label">Completed variants</div></div>
      <div class="card"><div class="kpi-number">{baseline['mae']:.3f}</div><div class="kpi-label">Anchor test MAE</div></div>
      <div class="card"><div class="kpi-number">{baseline['r2']:.4f}</div><div class="kpi-label">Anchor test R2</div></div>
      <div class="card"><div class="kpi-number">{best_covariate_row['test_mae']:.3f}</div><div class="kpi-label">Best covariate test MAE</div></div>
      <div class="card"><div class="kpi-number">{best_covariate_row['test_r2']:.4f}</div><div class="kpi-label">Best covariate test R2</div></div>
      <div class="card"><div class="kpi-number">{fmt_num(best_covariate_row['delta_vs_anchor_test_mae'])}</div><div class="kpi-label">Delta vs anchor test MAE</div></div>
    </div>

    <div class="section">
      <h2>1. Study Monitor</h2>
      <table>
        <tr><th>Variant</th><th>Status</th><th>Duration (min)</th><th>Artifacts OK</th><th>Monitor notes</th></tr>
        {monitor_rows}
      </table>
      <div class="note">
        This study tracks each run through the same closure gate: final metrics, training log, static covariate artifact, and the core plot bundle must all exist before a variant is treated as ready for comparison.
      </div>
    </div>

    <div class="section">
      <h2>2. Leaderboard and Core Takeaways</h2>
      <div class="row">
        <div>{embed_img("test_metric_leaderboard", "Test metric leaderboard")}</div>
        <div>{embed_img("delta_vs_anchor", "Delta vs anchor")}</div>
      </div>
      <table>
        <tr>
          <th>Variant</th><th>Prediction mode</th><th>Warm start</th><th>Feature levels</th>
          <th>Numeric</th><th>Categorical</th><th>Val MAE</th><th>Test MAE</th><th>Test R2</th><th>Test C-index</th><th>Delta test MAE vs anchor</th>
        </tr>
        {leaderboard_rows}
      </table>
      <h3>Findings</h3>
      <ul>{findings_html}</ul>
    </div>

    <div class="section">
      <h2>3. Training Dynamics and Generalization</h2>
      <div class="row">
        <div>{embed_img("training_overlay", "Training overlay")}</div>
        <div>{embed_img("generalization_gap", "Generalization gap")}</div>
      </div>
      <div class="note">
        Overlaying validation trajectories matters here because this core-v1 comparison is not just a leaderboard exercise. We want to know whether gains come from a better endpoint, faster convergence, or a cleaner generalization profile.
      </div>
    </div>

    <div class="section">
      <h2>4. Covariate Bundle Breadth</h2>
      <div class="row">
        <div>{embed_img("covariate_widths", "Covariate widths")}</div>
        <div>
          <table>
            <tr><th>Artifact</th><th>Path</th></tr>
            <tr><td>L1+2 parquet</td><td><code>{manifest['artifact_paths'].get('l12_parquet')}</code></td></tr>
            <tr><td>L1+2 metadata</td><td><code>{manifest['artifact_paths'].get('l12_metadata')}</code></td></tr>
            <tr><td>Filtered L3 parquet</td><td><code>{manifest['artifact_paths'].get('l3_filtered_parquet')}</code></td></tr>
            <tr><td>Filtered L3 metadata</td><td><code>{manifest['artifact_paths'].get('l3_filtered_metadata')}</code></td></tr>
            <tr><td>L3 review CSV</td><td><code>{manifest['artifact_paths'].get('l3_review_csv')}</code></td></tr>
          </table>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>5. Level-3 Missingness Review</h2>
      <div class="row">
        <div>{embed_img("level3_review", "Level-3 review")}</div>
        <div class="note">
          The filtered level-3 run is intentionally gated behind a missingness review. The selection plot below makes the thresholding explicit rather than hiding it inside a config comment.
        </div>
      </div>
      {level3_table_html or '<div class="missing">Missing level-3 review table.</div>'}
    </div>

    <div class="section">
      <h2>6. Variant Galleries</h2>
      {variant_cards}
    </div>

    <div class="section">
      <h2>7. Reproducibility</h2>
      <table>
        <tr><th>Item</th><th>Path</th></tr>
        <tr><td>Report ID</td><td><code>{REPORT_ID}</code></td></tr>
        <tr><td>Study manifest</td><td><code>{study_dir / STUDY_MANIFEST_FILENAMES[0]}</code></td></tr>
        <tr><td>Study summary CSV</td><td><code>{study_dir / STUDY_SUMMARY_FILENAMES[0]}</code></td></tr>
        <tr><td>Baseline metrics</td><td><code>{manifest['baseline_metrics_path']}</code></td></tr>
      </table>
      <p>Command to rerun the full study:</p>
      <p><code>python scripts/experiments/age_regression/run_gru_covariates_core_v1.py</code></p>
    </div>

    <div class="footer">{REPORT_ID} | Generated from {study_dir}</div>
  </div>
</body>
</html>"""


def main() -> None:
    args = parse_args()
    study_dir = (REPO_ROOT / args.study_dir).resolve()
    if not study_dir.exists():
        raise FileNotFoundError(f"Study directory does not exist: {study_dir}")

    manifest = load_study_manifest(study_dir)
    baseline_metrics = manifest["baseline_metrics"]
    variants = completed_variants(manifest)
    if not variants:
        raise ValueError("No completed variants found in the study manifest.")

    histories = load_training_histories(variants)
    leaderboard_df = pd.DataFrame(build_leaderboard_rows(variants, baseline_metrics))

    report_dir = study_dir / "reports"
    assets_dir = report_dir / "assets"
    write_csv_tables(report_dir, leaderboard_df, variants, manifest)

    charts = {
        "test_metric_leaderboard": build_test_metric_chart(leaderboard_df, assets_dir),
        "delta_vs_anchor": build_delta_chart(leaderboard_df, assets_dir),
        "training_overlay": build_training_overlay_chart(variants, histories, assets_dir),
        "generalization_gap": build_generalization_chart(leaderboard_df[leaderboard_df["variant_id"] != "gru_anchor_trial_15"], assets_dir),
        "covariate_widths": build_covariate_dim_chart(variants, assets_dir),
    }
    level3_chart, level3_table_html = build_level3_review_chart(manifest, assets_dir)
    charts["level3_review"] = level3_chart

    html = build_html(
        study_dir=study_dir,
        manifest=manifest,
        leaderboard_df=leaderboard_df,
        monitor_rows=build_monitor_rows(manifest),
        charts=charts,
        leaderboard_rows=build_leaderboard_table_rows(leaderboard_df),
        variant_cards=variant_gallery_html(variants),
        findings=build_findings(leaderboard_df, variants),
        level3_table_html=level3_table_html,
    )

    output_path = Path(args.output).resolve() if args.output else report_dir / DEFAULT_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Report generated: {output_path}")


if __name__ == "__main__":
    main()
