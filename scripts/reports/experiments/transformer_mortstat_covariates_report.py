"""Generate an HTML summary report for transformer_mortstat covariates tuning runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.reports.experiments.gru_mortstat_tuning_report import (
    build_loss_curve_chart,
    build_pr_curve_chart,
    build_research_progress_chart,
    build_roc_curve_chart,
    build_single_metric_curve_chart,
    build_threshold_candidate_rows,
    build_threshold_operating_rows,
    build_threshold_sweep_chart,
    ensure_study_plots,
    fmt_num,
    img_file_to_base64,
    load_completed_trials,
    load_json,
    load_probability_metrics,
    load_roc_curve_artifact,
    load_state_counts,
    load_threshold_artifacts,
    load_topk_summary,
    load_trial_bundle,
    load_yaml,
    resolve_latest_tuning_dir,
    resolve_research_trial,
)

DEFAULT_BASELINE_TUNING_ROOT = "experiments/transformer_mortstat_60m/scratch_tuning"


def _embed_image(image_b64: str, alt_text: str) -> str:
    if not image_b64:
        return f'<div class="missing">Missing plot: {alt_text}</div>'
    return f'<img alt="{alt_text}" src="data:image/png;base64,{image_b64}" />'


def _infer_family(best_config: dict, tuning_dir: Path) -> tuple[str, str]:
    output_dir = str(best_config.get("experiment", {}).get("output_dir", "")).lower()
    mode = str(best_config.get("model", {}).get("prediction_mode", "late_fusion")).lower()
    if "age_only" in output_dir:
        branch = "age_only"
        branch_label = "Age-Only"
    elif "level123" in output_dir:
        branch = "level123"
        branch_label = "Age + L1 + L2 + L3"
    elif "level12" in output_dir:
        branch = "level12"
        branch_label = "Age + L1 + L2"
    else:
        branch = "level1"
        branch_label = "Age + L1"
    mode_label = "Late-Fusion" if mode == "late_fusion" else "Residual-Fusion"
    return (
        f"Transformer Mortstat Covariates 60M {branch_label} {mode_label} Report",
        f"{branch}_{mode}",
    )


def _resolve_baseline_metrics_path(repo_root: Path) -> Path:
    tuning_dir = resolve_latest_tuning_dir((repo_root / DEFAULT_BASELINE_TUNING_ROOT).resolve())
    selection_summary = load_json(tuning_dir / "binary_model_selection_summary.json")
    trial_number = int(selection_summary.get("analysis_trial", selection_summary["winner_by_val_auprc"]["trial"]))
    baseline_metrics = tuning_dir / f"trial_{trial_number}" / "metrics" / "final_metrics_eval_only.json"
    if not baseline_metrics.exists():
        raise FileNotFoundError(f"Baseline metrics file does not exist: {baseline_metrics}")
    return baseline_metrics


def _optional_metric_chart(
    train_df: pd.DataFrame,
    *,
    column: str,
    title: str,
    ylabel: str,
    color: str,
    best_epoch: int,
) -> str:
    if column not in train_df.columns:
        return ""
    return build_single_metric_curve_chart(
        train_df,
        column=column,
        title=title,
        ylabel=ylabel,
        color=color,
        best_epoch=best_epoch,
    )


def _build_metric_comparison_rows(baseline: dict, multimodal: dict) -> str:
    metrics = [
        ("AUROC", "auroc"),
        ("AUPRC", "auprc"),
        ("Logloss", "logloss"),
        ("Brier", "brier"),
    ]
    rows: list[str] = []
    for label, key in metrics:
        rows.append(
            "<tr>"
            f"<td>{label}</td>"
            f"<td>{fmt_num(baseline['test'].get(key))}</td>"
            f"<td>{fmt_num(multimodal['test'].get(key))}</td>"
            f"<td>{fmt_num(float(multimodal['test'].get(key, float('nan'))) - float(baseline['test'].get(key, float('nan'))))}</td>"
            "</tr>"
        )
    return "".join(rows)


def _build_topk_rows(topk_df: pd.DataFrame) -> str:
    if topk_df.empty:
        return '<tr><td colspan="7">No post-eval rows found.</td></tr>'
    rows: list[str] = []
    for row in topk_df.to_dict(orient="records"):
        rows.append(
            "<tr>"
            f"<td>{int(row['rank'])}</td>"
            f"<td>{int(row['trial'])}</td>"
            f"<td>{fmt_num(row.get('val_auprc'))}</td>"
            f"<td>{fmt_num(row.get('test_auroc'))}</td>"
            f"<td>{fmt_num(row.get('test_auprc'))}</td>"
            f"<td>{fmt_num(row.get('test_logloss'))}</td>"
            f"<td>{fmt_num(row.get('selected_threshold'))}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_html(tuning_dir: Path, baseline_metrics_path: Path) -> str:
    best_config = load_yaml(tuning_dir / "best_config.yaml")
    report_title, report_key = _infer_family(best_config, tuning_dir)
    ensure_study_plots(tuning_dir, str(best_config["tuning"]["study_name"]))

    tuning_df = load_completed_trials(tuning_dir)
    topk_df = load_topk_summary(tuning_dir)
    best_trial, _selection_summary = resolve_research_trial(tuning_dir, topk_df)
    best_trial, _original_metrics, best_trial_config, best_train_df = load_trial_bundle(tuning_dir, best_trial)
    best_metrics = load_probability_metrics(tuning_dir, best_trial)
    threshold_comparison, threshold_sweep_df, pr_curve_df = load_threshold_artifacts(tuning_dir, best_trial)
    roc_curve_df = load_roc_curve_artifact(tuning_dir, best_trial)
    state_counts = load_state_counts(tuning_dir, str(best_config["tuning"]["study_name"]))
    static_artifact = load_yaml(tuning_dir / f"trial_{best_trial}" / "artifacts" / "static_covariates.yaml")
    baseline_metrics = load_json(baseline_metrics_path)

    plots_dir = tuning_dir / "plots"
    optimization_history = img_file_to_base64(plots_dir / "optimization_history.png")
    param_importance = img_file_to_base64(plots_dir / "param_importance.png")
    parallel_coordinate = img_file_to_base64(plots_dir / "parallel_coordinate.png")
    progress_chart = build_research_progress_chart(tuning_df)

    best_epoch = int(best_train_df["epoch"].iloc[best_train_df["val_auprc"].astype(float).idxmax()])
    loss_chart = build_loss_curve_chart(best_train_df, best_epoch=best_epoch)
    auroc_chart = _optional_metric_chart(
        best_train_df,
        column="val_auroc",
        title="Validation AUROC by Epoch",
        ylabel="AUROC",
        color="#0a6e8a",
        best_epoch=best_epoch,
    )
    auprc_chart = _optional_metric_chart(
        best_train_df,
        column="val_auprc",
        title="Validation AUPRC by Epoch",
        ylabel="AUPRC",
        color="#fb8500",
        best_epoch=best_epoch,
    )
    logloss_chart = _optional_metric_chart(
        best_train_df,
        column="val_logloss",
        title="Validation Logloss by Epoch",
        ylabel="Logloss",
        color="#ef476f",
        best_epoch=best_epoch,
    )

    prevalence = float(best_metrics.get("val", {}).get("positive_rate", 0.0))
    threshold_chart = build_threshold_sweep_chart(threshold_sweep_df, threshold_comparison)
    pr_chart = build_pr_curve_chart(pr_curve_df, prevalence=prevalence)
    roc_chart = build_roc_curve_chart(roc_curve_df, best_metrics.get("val", {}).get("auroc"))

    refit_dir = tuning_dir / "winner_refit_trainval"
    refit_loss = img_file_to_base64(refit_dir / "plots" / "loss_curves.png") if refit_dir.exists() else ""
    refit_metrics_path = refit_dir / "metrics" / "final_metrics.json"
    refit_metrics = load_json(refit_metrics_path) if refit_metrics_path.exists() else None
    selected_threshold = best_metrics.get("meta", {}).get("selected_threshold")
    numeric_columns = static_artifact.get("numeric_columns", [])
    categorical_columns = static_artifact.get("categorical_columns", [])

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{report_title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #f5f7fb; color: #14213d; }}
    .page {{ max-width: 1320px; margin: 0 auto; padding: 24px; }}
    .section {{ background: white; border-radius: 16px; padding: 20px 24px; margin-bottom: 18px; box-shadow: 0 10px 30px rgba(20, 33, 61, 0.08); }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .card {{ background: linear-gradient(180deg, #f8fbff 0%, #edf4ff 100%); border: 1px solid #dbe8ff; border-radius: 14px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #52607a; text-transform: uppercase; letter-spacing: 0.04em; }}
    .card .value {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e6ebf3; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f8fbff; }}
    img {{ width: 100%; border: 1px solid #dfe7f3; border-radius: 12px; background: #fff; }}
    code {{ background: #f1f5fb; padding: 0 4px; border-radius: 4px; }}
    .missing {{ border: 1px dashed #c7d2e5; border-radius: 12px; padding: 18px; color: #60708a; background: #fbfcfe; }}
  </style>
</head>
<body>
  <div class="page">
    <div class="section">
      <h1>{report_title}</h1>
      <p>Generated automatically after tuning/refit completion so the multimodal Transformer mortality runs keep their training dynamics and threshold diagnostics in sync with the latest artifacts.</p>
      <div class="cards">
        <div class="card"><div class="label">Completed trials</div><div class="value">{len(tuning_df)}</div></div>
        <div class="card"><div class="label">Best trial</div><div class="value">#{best_trial}</div></div>
        <div class="card"><div class="label">Best val AUROC</div><div class="value">{fmt_num(best_metrics['val']['auroc'])}</div></div>
        <div class="card"><div class="label">Best val AUPRC</div><div class="value">{fmt_num(best_metrics['val']['auprc'])}</div></div>
        <div class="card"><div class="label">Winner test AUROC</div><div class="value">{fmt_num(best_metrics['test']['auroc'])}</div></div>
        <div class="card"><div class="label">Winner test AUPRC</div><div class="value">{fmt_num(best_metrics['test']['auprc'])}</div></div>
      </div>
    </div>

    <div class="section">
      <h2>Run Summary</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Tuning dir</td><td><code>{tuning_dir}</code></td></tr>
        <tr><td>Study name</td><td><code>{best_config['tuning']['study_name']}</code></td></tr>
        <tr><td>Trial states</td><td><code>{dict(state_counts)}</code></td></tr>
        <tr><td>Prediction mode</td><td><code>{best_trial_config['model']['prediction_mode']}</code></td></tr>
        <tr><td>Windowing</td><td><code>seq_len={best_trial_config['windowing']['seq_len']}</code>, <code>stride_ratio={best_trial_config['windowing']['stride_ratio']}</code>, <code>target_mode={best_trial_config['windowing']['target_mode']}</code></td></tr>
        <tr><td>Transformer backbone</td><td><code>d_model={best_trial_config['model']['d_model']}</code>, <code>nhead={best_trial_config['model']['nhead']}</code>, <code>num_layers={best_trial_config['model']['num_layers']}</code>, <code>dim_feedforward={best_trial_config['model']['dim_feedforward']}</code></td></tr>
        <tr><td>Static numeric columns</td><td><code>{', '.join(numeric_columns) if numeric_columns else '(none)'}</code></td></tr>
        <tr><td>Static categorical columns</td><td><code>{', '.join(categorical_columns) if categorical_columns else '(none)'}</code></td></tr>
        <tr><td>Warm-start checkpoint</td><td><code>{best_config['experiment'].get('init_checkpoint')}</code></td></tr>
        <tr><td>Selected threshold</td><td>{fmt_num(selected_threshold)}</td></tr>
      </table>
    </div>

    <div class="section">
      <h2>Wearable-Only Baseline Comparison</h2>
      <table>
        <tr><th>Metric</th><th>Transformer Baseline</th><th>Multimodal</th><th>Delta</th></tr>
        {_build_metric_comparison_rows(baseline_metrics, best_metrics)}
      </table>
      <p style="margin-top: 12px;">Baseline source: <code>{baseline_metrics_path}</code></p>
    </div>

    <div class="section">
      <h2>Study Plots</h2>
      <div class="grid">
        {_embed_image(optimization_history, "Optimization history")}
        {_embed_image(param_importance, "Parameter importance")}
        {_embed_image(parallel_coordinate, "Parallel coordinate")}
        {_embed_image(progress_chart, "Completed trial progress")}
      </div>
    </div>

    <div class="section">
      <h2>Best Trial Training Dynamics</h2>
      <p>These are epoch-wise metric trajectories for the selected multimodal winner. They are not ROC operating curves.</p>
      <div class="grid">
        {_embed_image(loss_chart, "Loss curves")}
        {_embed_image(auroc_chart, "Validation AUROC by epoch")}
        {_embed_image(auprc_chart, "Validation AUPRC by epoch")}
        {_embed_image(logloss_chart, "Validation logloss by epoch")}
      </div>
    </div>

    <div class="section">
      <h2>Threshold Diagnostics</h2>
      <p>This section shows true operating curves on the validation split. The ROC chart uses false positive rate on the x-axis and true positive rate on the y-axis.</p>
      <div class="grid">
        {_embed_image(roc_chart, "Validation ROC curve")}
        {_embed_image(threshold_chart, "Threshold sweep")}
        {_embed_image(pr_chart, "Precision recall curve")}
      </div>
      <div class="grid">
        <div>
          <h3>Operating Point</h3>
          <table>
            <tr><th>Metric</th><th>Value</th></tr>
            {build_threshold_operating_rows(threshold_comparison)}
          </table>
        </div>
        <div>
          <h3>Candidate Thresholds</h3>
          <table>
            <tr><th>Threshold</th><th>Balanced Acc.</th><th>F1</th><th>Youden J</th></tr>
            {build_threshold_candidate_rows(threshold_sweep_df)}
          </table>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Top-K Post Evaluation</h2>
      <table>
        <tr><th>Rank</th><th>Trial</th><th>Val AUPRC</th><th>Test AUROC</th><th>Test AUPRC</th><th>Test Logloss</th><th>Threshold</th></tr>
        {_build_topk_rows(topk_df)}
      </table>
    </div>

    <div class="section">
      <h2>Final Refit</h2>
      <table>
        <tr><th>Item</th><th>Value</th></tr>
        <tr><td>Refit dir</td><td><code>{refit_dir}</code></td></tr>
        <tr><td>Metrics file</td><td><code>{refit_metrics_path}</code></td></tr>
        <tr><td>Refit test AUROC</td><td>{fmt_num(refit_metrics.get('test', {}).get('auroc')) if refit_metrics is not None else 'N/A'}</td></tr>
        <tr><td>Refit test AUPRC</td><td>{fmt_num(refit_metrics.get('test', {}).get('auprc')) if refit_metrics is not None else 'N/A'}</td></tr>
        <tr><td>Refit test logloss</td><td>{fmt_num(refit_metrics.get('test', {}).get('logloss')) if refit_metrics is not None else 'N/A'}</td></tr>
        <tr><td>Report key</td><td><code>{report_key}</code></td></tr>
      </table>
      <div style="margin-top: 16px;">{_embed_image(refit_loss, "Refit loss curves")}</div>
    </div>
  </div>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an HTML summary report for transformer_mortstat covariates tuning.")
    parser.add_argument("--tuning-dir", type=str, default=None, help="Path to a specific tuning run directory.")
    parser.add_argument("--baseline-metrics", type=str, default=None, help="Optional wearable-only baseline metrics path.")
    parser.add_argument("--output", type=str, default=None, help="Optional output HTML path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    if args.tuning_dir:
        tuning_dir = (repo_root / args.tuning_dir).resolve()
    else:
        raise ValueError("--tuning-dir is required for transformer_mortstat_covariates_report.py")

    baseline_metrics_path = (
        (repo_root / args.baseline_metrics).resolve()
        if args.baseline_metrics
        else _resolve_baseline_metrics_path(repo_root)
    )

    best_config = load_yaml(tuning_dir / "best_config.yaml")
    _title, report_key = _infer_family(best_config, tuning_dir)
    default_output = tuning_dir / "reports" / f"transformer_mortstat_covariates_60m_{report_key}_summary.html"
    output_path = Path(args.output).resolve() if args.output else default_output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_html(tuning_dir, baseline_metrics_path), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
