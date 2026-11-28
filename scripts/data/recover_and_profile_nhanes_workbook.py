#!/usr/bin/env python3
"""Recover and profile the NHANES workbook structure for schema inspection."""

from __future__ import annotations

import argparse
import math
import re
import struct
import sys
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except Exception:  # pragma: no cover - optional dependency
    sns = None


LOCAL_FILE_HEADER = b"PK\x03\x04"
DATA_DESCRIPTOR = b"PK\x07\x08"
ROW_RE = re.compile(rb'<row[^>]* r="(\d+)"[^>]*>(.*?)</row>', re.DOTALL)
CELL_RE = re.compile(rb'<c r="([A-Z]+)\d+"([^>]*)>(.*?)</c>', re.DOTALL)
VALUE_RE = re.compile(rb"<v>(.*?)</v>", re.DOTALL)


def excel_col_to_index(label: str) -> int:
    value = 0
    for char in label:
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def decompress_local_entry(
    blob: bytes, start: int, compression: int, flags: int, compressed_size: int
) -> tuple[bytes, int]:
    if compression == 0:
        end = start + compressed_size
        return blob[start:end], end

    if compression != 8:
        raise ValueError(f"Unsupported ZIP compression method: {compression}")

    decoder = zlib.decompressobj(-15)
    chunk_size = 1 << 16
    cursor = start
    output = bytearray()

    while cursor < len(blob):
        chunk = blob[cursor : cursor + chunk_size]
        if not chunk:
            break
        output.extend(decoder.decompress(chunk))
        cursor += len(chunk) - len(decoder.unconsumed_tail)
        if decoder.eof:
            if decoder.unused_data:
                cursor -= len(decoder.unused_data)
            break

    end = cursor
    if decoder.eof and (flags & 0x08):
        dd_cursor = end
        if blob[dd_cursor : dd_cursor + 4] == DATA_DESCRIPTOR:
            dd_cursor += 4
        if dd_cursor + 12 <= len(blob):
            dd_cursor += 12
            end = dd_cursor

    return bytes(output), end


def extract_zip_entries(blob: bytes) -> dict[str, bytes]:
    cursor = 0
    entries: dict[str, bytes] = {}

    while cursor + 30 <= len(blob):
        start = blob.find(LOCAL_FILE_HEADER, cursor)
        if start == -1 or start + 30 > len(blob):
            break

        (
            _version,
            flags,
            compression,
            _mtime,
            _mdate,
            _crc32,
            compressed_size,
            _uncompressed_size,
            name_len,
            extra_len,
        ) = struct.unpack("<HHHHHIIIHH", blob[start + 4 : start + 30])

        name_start = start + 30
        name_end = name_start + name_len
        extra_end = name_end + extra_len
        name = blob[name_start:name_end].decode("utf-8", "replace")
        payload, end = decompress_local_entry(
            blob, extra_end, compression, flags, compressed_size
        )
        entries[name] = payload

        if end <= start:
            break
        cursor = end

    return entries


def recover_sheet_xml_bytes(workbook_path: Path) -> bytes:
    blob = workbook_path.read_bytes()
    entries = extract_zip_entries(blob)
    try:
        return entries["xl/worksheets/sheet1.xml"]
    except KeyError as exc:
        recovered = ", ".join(sorted(entries))
        raise RuntimeError(
            f"Could not recover xl/worksheets/sheet1.xml. Recovered entries: {recovered}"
        ) from exc


def parse_sheet_rows(sheet_xml: bytes) -> tuple[pd.DataFrame, dict[int, int]]:
    rows: list[list[float]] = []
    row_numbers: list[int] = []
    header_row: dict[int, int] = {}
    max_col = -1

    for row_match in ROW_RE.finditer(sheet_xml):
        row_number = int(row_match.group(1))
        cells_blob = row_match.group(2)
        row_values: dict[int, float] = {}

        for cell_match in CELL_RE.finditer(cells_blob):
            coord = cell_match.group(1).decode("ascii")
            col_idx = excel_col_to_index(coord)
            value_match = VALUE_RE.search(cell_match.group(3))
            if value_match is None:
                continue

            raw_value = value_match.group(1).decode("utf-8", "replace")
            if not raw_value:
                continue

            if row_number == 1:
                try:
                    header_row[col_idx] = int(float(raw_value))
                except ValueError:
                    continue
            else:
                try:
                    row_values[col_idx] = float(raw_value)
                except ValueError:
                    continue

            max_col = max(max_col, col_idx)

        if row_number > 1 and row_values:
            row_numbers.append(row_number)
            rows.append([row_values.get(idx, np.nan) for idx in range(max_col + 1)])

    frame = pd.DataFrame(
        rows, index=row_numbers, columns=[f"XLSX_COL_{idx:03d}" for idx in range(max_col + 1)]
    )
    frame.index.name = "source_row_number"
    return frame, header_row


def build_csv_reference(total_csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(total_csv_path, low_memory=False)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.drop_duplicates(subset=["SEQN"]).copy()
    return df


def infer_seqn_column(recovered_df: pd.DataFrame, reference_df: pd.DataFrame) -> str:
    seqn_values = set(reference_df["SEQN"].dropna().astype(float).tolist())
    best_column = recovered_df.columns[0]
    best_score = -1.0

    for column in recovered_df.columns:
        series = recovered_df[column].dropna()
        if series.empty:
            continue
        score = series.isin(seqn_values).mean()
        if score > best_score:
            best_score = score
            best_column = column

    return best_column


def column_match_score(
    recovered: pd.Series, reference: pd.Series
) -> tuple[float, int, int, int]:
    both_missing = recovered.isna() & reference.isna()
    both_present = recovered.notna() & reference.notna()
    compared = int(both_present.sum())
    if compared:
        close = np.isclose(
            recovered[both_present].astype(float).to_numpy(),
            reference[both_present].astype(float).to_numpy(),
            rtol=1e-7,
            atol=1e-7,
            equal_nan=False,
        )
        present_matches = int(close.sum())
    else:
        present_matches = 0

    disagreements = int((recovered.isna() ^ reference.isna()).sum()) + (compared - present_matches)
    total = len(recovered)
    score = (present_matches + int(both_missing.sum())) / total if total else 0.0
    return score, present_matches, compared, disagreements


def infer_column_mapping(
    recovered_df: pd.DataFrame, reference_df: pd.DataFrame
) -> tuple[dict[str, str], str, pd.Series]:
    seqn_column = infer_seqn_column(recovered_df, reference_df)
    seqn_series = recovered_df[seqn_column].round().astype("Int64")
    valid_mask = seqn_series.notna() & seqn_series.isin(reference_df["SEQN"])
    valid_seqn = seqn_series[valid_mask].astype(int)

    aligned_recovered = recovered_df.loc[valid_mask].copy()
    aligned_reference = (
        reference_df.set_index("SEQN").loc[valid_seqn.to_list()].reset_index(drop=False)
    )
    aligned_recovered = aligned_recovered.reset_index(drop=True)

    candidate_columns = [column for column in aligned_reference.columns if column != "SEQN"]
    remaining_candidates = set(candidate_columns)
    mapping: dict[str, str] = {seqn_column: "SEQN"}

    for recovered_column in recovered_df.columns:
        if recovered_column == seqn_column:
            continue

        best_candidate = None
        best_tuple = (-1.0, -1, -1, math.inf)
        recovered_series = aligned_recovered[recovered_column]

        for candidate in remaining_candidates:
            stats = column_match_score(recovered_series, aligned_reference[candidate])
            score_tuple = (stats[0], stats[1], stats[2], -stats[3])
            if score_tuple > best_tuple:
                best_tuple = score_tuple
                best_candidate = candidate

        if best_candidate is None:
            continue

        score, present_matches, compared, disagreements = best_tuple[0], best_tuple[1], best_tuple[2], -best_tuple[3]
        if disagreements == 0 and (compared >= 20 or score > 0.999):
            mapping[recovered_column] = best_candidate
            remaining_candidates.remove(best_candidate)

    return mapping, seqn_column, seqn_series


def rename_recovered_columns(
    recovered_df: pd.DataFrame, mapping: dict[str, str]
) -> pd.DataFrame:
    renamed = recovered_df.copy()
    used_names: set[str] = set()
    final_names: list[str] = []

    for column in renamed.columns:
        target = mapping.get(column, column)
        if target in used_names:
            suffix = 2
            while f"{target}_{suffix}" in used_names:
                suffix += 1
            target = f"{target}_{suffix}"
        final_names.append(target)
        used_names.add(target)

    renamed.columns = final_names
    return renamed


def load_schema_metadata(schema_path: Path) -> dict[str, dict[str, str]]:
    schema = pd.read_excel(schema_path, sheet_name="05-06", header=None)
    rename = {
        "LBDHDL": "HDD",
        "ALD100": "ALQ101",
        "ELIGSTAT ": "eligstat",
        "MORTSTAT ": "mortstat",
        "UCOD_LEADING ": "ucod_leading",
        "DIABETES ": "diabetes",
        "HYPERTEN ": "hyperten",
        "PERMTH_INT ": "permth_int",
        "PERMTH_EXM ": "permth_exm",
    }

    metadata: dict[str, dict[str, str]] = {}
    for _, row in schema.iterrows():
        level = row[3]
        variable = row[4]
        description = row[5]
        if pd.isna(variable):
            continue
        normalized = rename.get(variable, variable)
        metadata[normalized] = {
            "level": "" if pd.isna(level) else str(level).strip(),
            "description": "" if pd.isna(description) else str(description),
        }
    return metadata


def summarize_missingness(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean() * 100).values,
        }
    )
    summary = summary.sort_values(["missing_pct", "missing_count"], ascending=[False, False])
    return summary.reset_index(drop=True)


def classify_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_like: list[str] = []
    numeric_like: list[str] = []

    for column in df.columns:
        if column == "SEQN":
            continue
        series = df[column]
        unique_non_null = series.dropna().nunique()
        if unique_non_null <= 12 and series.dropna().apply(float.is_integer).all():
            categorical_like.append(column)
        else:
            numeric_like.append(column)

    return categorical_like, numeric_like


def format_range(series: pd.Series) -> str:
    clean = series.dropna()
    if clean.empty:
        return "NA"
    return f"{clean.min():.3g} .. {clean.max():.3g}"


def save_plot_missing_bar(missing_df: pd.DataFrame, output_path: Path) -> None:
    top = missing_df.head(25).copy()
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(top["column"][::-1], top["missing_pct"][::-1], color="#ce6a45")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("")
    ax.set_title("Top Missingness by Column")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_plot_missing_heatmap(df: pd.DataFrame, missing_df: pd.DataFrame, output_path: Path) -> None:
    top_columns = missing_df.head(25)["column"].tolist()
    sample = df[top_columns].head(400).isna().astype(int).to_numpy().T

    fig, ax = plt.subplots(figsize=(14, 8))
    image = ax.imshow(sample, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_yticks(range(len(top_columns)))
    ax.set_yticklabels(top_columns)
    ax.set_xlabel("Sampled rows")
    ax.set_title("Missingness Heatmap: Top 25 Columns by Missing Rate")
    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label("1 = missing")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_plot_numeric_distributions(df: pd.DataFrame, output_path: Path) -> None:
    preferred = [
        "RIDAGEYR",
        "BMXBMI",
        "BMXWAIST",
        "BPXSY",
        "BPXDI",
        "LBXGH",
        "LBXCRP",
        "LBXTC",
    ]
    columns = [column for column in preferred if column in df.columns]
    if not columns:
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    axes = axes.flatten()
    for ax, column in zip(axes, columns):
        series = df[column].dropna()
        if series.empty:
            continue
        ax.hist(series, bins=30, color="#4c78a8", edgecolor="white", alpha=0.9)
        ax.set_title(column)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[len(columns) :]:
        ax.axis("off")
    fig.suptitle("Core Numeric Distributions", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_plot_categorical_distributions(df: pd.DataFrame, output_path: Path) -> None:
    preferred = ["RIAGENDR", "INDHHINC", "PAD020", "PAD320", "PAD200", "DIQ010", "MCQ010"]
    columns = [column for column in preferred if column in df.columns]
    if not columns:
        return

    fig, axes = plt.subplots(math.ceil(len(columns) / 2), 2, figsize=(14, 10))
    axes = np.atleast_1d(axes).flatten()

    for ax, column in zip(axes, columns):
        counts = df[column].value_counts(dropna=False).sort_index()
        labels = ["NA" if pd.isna(index) else str(int(index)) if float(index).is_integer() else str(index) for index in counts.index]
        ax.bar(labels, counts.values, color="#59a14f")
        ax.set_title(column)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[len(columns) :]:
        ax.axis("off")

    fig.suptitle("Selected Categorical / Ordinal Distributions", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_plot_correlation(df: pd.DataFrame, output_path: Path) -> None:
    columns = [column for column in ["RIDAGEYR", "BMXBMI", "BMXWAIST", "BPXSY", "BPXDI", "LBXGH", "LBXCRP", "LBXTC"] if column in df.columns]
    if len(columns) < 2:
        return

    corr = df[columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    if sns is not None:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    else:
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(image, ax=ax)
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels(columns, rotation=45, ha="right")
        ax.set_yticks(range(len(columns)))
        ax.set_yticklabels(columns)
    ax.set_title("Correlation of Core Numeric Variables")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def calculate_outlier_summary(df: pd.DataFrame, columns: list[str]) -> list[tuple[str, float]]:
    summary: list[tuple[str, float]] = []
    for column in columns:
        series = df[column].dropna()
        if len(series) < 10:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        pct = ((series < lower) | (series > upper)).mean() * 100
        summary.append((column, float(pct)))
    return sorted(summary, key=lambda item: item[1], reverse=True)


def write_report(
    report_path: Path,
    workbook_path: Path,
    recovered_df: pd.DataFrame,
    mapped_df: pd.DataFrame,
    mapping: dict[str, str],
    schema_metadata: dict[str, dict[str, str]],
    missing_df: pd.DataFrame,
    categorical_columns: list[str],
    numeric_columns: list[str],
    output_dir: Path,
) -> None:
    mapped_columns = [column for column in mapped_df.columns if not column.startswith("XLSX_COL_")]
    unmapped_columns = [column for column in mapped_df.columns if column.startswith("XLSX_COL_")]
    duplicate_seqn = int(mapped_df["SEQN"].duplicated().sum()) if "SEQN" in mapped_df.columns else -1
    numeric_outliers = calculate_outlier_summary(
        mapped_df,
        [column for column in ["RIDAGEYR", "BMXBMI", "BMXWAIST", "BPXSY", "BPXDI", "LBXGH", "LBXCRP", "LBXTC"] if column in mapped_df.columns],
    )

    lines = [
        "# NHANES Filtered Final Workbook Recovery and Data Quality Report",
        "",
        f"- Source workbook: `{workbook_path}`",
        "- Structural note: the workbook ZIP central directory is damaged; analysis below is based on recovered `sheet1.xml` rows.",
        f"- Recovered shape: `{mapped_df.shape[0]:,}` rows x `{mapped_df.shape[1]}` columns",
        f"- Column mapping recovered from `NHANES_total.csv`: `{len(mapped_columns)}` named columns",
        f"- Unmapped columns: `{len(unmapped_columns)}`",
        f"- Duplicate `SEQN`: `{duplicate_seqn}`",
        "",
        "## Cleanliness Verdict",
        "",
        "- The table content looks largely analyzable after recovery: numeric values line up with `NHANES_total.csv`, and `SEQN` appears unique.",
        "- The workbook file itself is not clean: it is structurally corrupted and cannot be opened by `pandas` or `openpyxl` without recovery logic.",
        f"- Missingness is still material: `{int((missing_df['missing_pct'] > 20).sum())}` columns exceed 20% missing, though only `{int((missing_df['missing_pct'] > 40).sum())}` exceed 40%.",
        "",
        "## Coverage Summary",
        "",
        f"- Numeric-like columns: `{len(numeric_columns)}`",
        f"- Categorical / ordinal-like columns: `{len(categorical_columns)}`",
        f"- Mean missingness across columns: `{missing_df['missing_pct'].mean():.2f}%`",
        f"- Median missingness across columns: `{missing_df['missing_pct'].median():.2f}%`",
        "",
        "## Top Missing Columns",
        "",
    ]

    for _, row in missing_df.head(15).iterrows():
        description = schema_metadata.get(row["column"], {}).get("description", "")
        suffix = f" - {description}" if description else ""
        lines.append(
            f"- `{row['column']}`: `{row['missing_pct']:.2f}%` missing (`{int(row['missing_count']):,}` rows){suffix}"
        )

    lines.extend(
        [
            "",
            "## Core Numeric Ranges",
            "",
        ]
    )

    for column in ["RIDAGEYR", "BMXBMI", "BMXWAIST", "BPXSY", "BPXDI", "LBXGH", "LBXCRP", "LBXTC"]:
        if column in mapped_df.columns:
            lines.append(f"- `{column}`: `{format_range(mapped_df[column])}`")

    lines.extend(["", "## Outlier Rates by IQR Rule", ""])
    for column, pct in numeric_outliers[:10]:
        lines.append(f"- `{column}`: `{pct:.2f}%` rows flagged as IQR outliers")

    lines.extend(["", "## Generated Artifacts", ""])
    for artifact in sorted(output_dir.iterdir()):
        if artifact.is_file():
            lines.append(f"- `{artifact.name}`")

    if unmapped_columns:
        lines.extend(["", "## Unmapped Columns", ""])
        for column in unmapped_columns:
            lines.append(f"- `{column}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workbook",
        type=Path,
        default=Path("data/raw/NHANES_filtered_final.xlsx"),
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("data/raw/NHANES_total.csv"),
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("data/raw/nhanes 03040506.xlsx"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("draft"),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if sns is not None:
        sns.set_theme(style="whitegrid")
    plt.rcParams["figure.facecolor"] = "white"

    sheet_xml = recover_sheet_xml_bytes(args.workbook)
    recovered_df, _header_row = parse_sheet_rows(sheet_xml)
    reference_df = build_csv_reference(args.reference_csv)
    mapping, _seqn_column, _seqn_series = infer_column_mapping(recovered_df, reference_df)
    mapped_df = rename_recovered_columns(recovered_df, mapping)

    if "SEQN" in mapped_df.columns:
        mapped_df["SEQN"] = mapped_df["SEQN"].round().astype("Int64")

    schema_metadata = load_schema_metadata(args.schema)
    missing_df = summarize_missingness(mapped_df)
    categorical_columns, numeric_columns = classify_columns(mapped_df)

    mapped_df.to_csv(
        args.output_dir / "nhanes_filtered_final_recovered.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(
        {
            "recovered_column": recovered_df.columns,
            "mapped_column": [mapping.get(column, "") for column in recovered_df.columns],
        }
    ).to_csv(args.output_dir / "nhanes_column_mapping.csv", index=False)
    missing_df.to_csv(args.output_dir / "nhanes_missingness_summary.csv", index=False)

    save_plot_missing_bar(missing_df, args.output_dir / "nhanes_missingness_by_column.png")
    save_plot_missing_heatmap(
        mapped_df, missing_df, args.output_dir / "nhanes_missingness_heatmap_top25.png"
    )
    save_plot_numeric_distributions(
        mapped_df, args.output_dir / "nhanes_core_numeric_distributions.png"
    )
    save_plot_categorical_distributions(
        mapped_df, args.output_dir / "nhanes_selected_categorical_distributions.png"
    )
    save_plot_correlation(mapped_df, args.output_dir / "nhanes_core_correlation_heatmap.png")

    write_report(
        args.output_dir / "nhanes_filtered_final_data_quality_report.md",
        args.workbook,
        recovered_df,
        mapped_df,
        mapping,
        schema_metadata,
        missing_df,
        categorical_columns,
        numeric_columns,
        args.output_dir,
    )

    print(f"Recovered rows: {mapped_df.shape[0]}")
    print(f"Recovered columns: {mapped_df.shape[1]}")
    print(f"Mapped columns: {sum(1 for value in mapping.values() if value)}")
    print(f"Output dir: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
