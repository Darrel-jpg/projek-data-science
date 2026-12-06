"""Modul pemuatan dan eksplorasi awal dataset (Data Understanding)."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATASET_DIR, DEFAULT_TARGET_COLUMN, PREFERRED_DATASET_FILENAME


class DatasetNotFoundError(FileNotFoundError):
    """Error ketika folder atau file dataset lokal tidak ditemukan."""


class DatasetValidationError(ValueError):
    """Error ketika struktur, kolom, atau isi dataset tidak valid."""


def resolve_dataset_path(dataset_dir: Path | None = None) -> Path:
    """Menemukan file CSV dataset secara otomatis di dalam folder dataset."""
    target_dir = dataset_dir if dataset_dir is not None else DATASET_DIR

    if not target_dir.exists() or not target_dir.is_dir():
        raise DatasetNotFoundError(
            f"Folder dataset tidak ditemukan di: {target_dir}. "
            "Pastikan folder 'dataset/' tersedia pada root proyek."
        )

    csv_files = sorted(target_dir.glob("*.csv"))
    if not csv_files:
        raise DatasetNotFoundError(
            f"Tidak ada file CSV yang ditemukan di folder: {target_dir}."
        )

    preferred_path = target_dir / PREFERRED_DATASET_FILENAME
    if preferred_path.exists():
        return preferred_path

    if len(csv_files) == 1:
        return csv_files[0]

    file_names = ", ".join(p.name for p in csv_files)
    raise DatasetValidationError(
        f"Ditemukan lebih dari satu file CSV di {target_dir} ({file_names}) "
        f"dan file default '{PREFERRED_DATASET_FILENAME}' tidak ada."
    )


def load_dataset(dataset_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    """Memuat dataset CSV lokal dan memvalidasi kelengkapan dasarnya."""
    resolved_path = dataset_path if dataset_path is not None else resolve_dataset_path()

    if not resolved_path.exists() or not resolved_path.is_file():
        raise DatasetNotFoundError(
            f"File dataset tidak ditemukan di: {resolved_path}."
        )

    try:
        df = pd.read_csv(resolved_path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Gagal membaca file CSV '{resolved_path.name}': {exc}"
        ) from exc

    if df.empty or df.shape[1] == 0:
        raise DatasetValidationError(
            f"Dataset '{resolved_path.name}' kosong atau tidak memiliki kolom."
        )

    # Bersihkan spasi berlebih pada nama kolom tanpa mengubah nama asli yang sudah bersih.
    df.columns = [str(col).strip() for col in df.columns]
    return df, resolved_path


def infer_schema(
    df: pd.DataFrame,
    preferred_target: str = DEFAULT_TARGET_COLUMN,
) -> tuple[list[str], str]:
    """Menentukan kolom fitur numerik dan kolom target secara aktual dari DataFrame."""
    if preferred_target in df.columns:
        target_col = preferred_target
    else:
        non_numeric_cols = [
            col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])
        ]
        if not non_numeric_cols:
            raise DatasetValidationError(
                f"Kolom target '{preferred_target}' tidak ditemukan dan tidak ada kolom "
                "kategorikal yang dapat digunakan sebagai target klasifikasi."
            )
        target_col = non_numeric_cols[-1]

    feature_cols = [
        col
        for col in df.columns
        if col != target_col and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not feature_cols:
        raise DatasetValidationError(
            "Tidak ditemukan kolom fitur numerik yang valid pada dataset."
        )

    n_classes = df[target_col].dropna().nunique()
    if n_classes < 2:
        raise DatasetValidationError(
            f"Kolom target '{target_col}' harus memiliki minimal 2 kelas tanaman "
            f"(ditemukan {n_classes})."
        )

    return feature_cols, target_col


def explore_dataset(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Menghasilkan ringkasan lengkap Data Understanding dari dataset aktual."""
    n_rows, n_cols = df.shape
    file_size_bytes = dataset_path.stat().st_size if dataset_path and dataset_path.exists() else None

    column_rows: list[dict[str, Any]] = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        column_rows.append(
            {
                "Kolom": col,
                "Tipe Data": str(df[col].dtype),
                "Peran": "Target" if col == target_col else ("Fitur" if col in feature_cols else "Lainnya"),
                "Non-Null": int(df[col].notna().sum()),
                "Missing Values": missing_count,
                "Missing (%)": round((missing_count / n_rows) * 100, 2) if n_rows else 0.0,
            }
        )
    column_info_df = pd.DataFrame(column_rows)

    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    duplicate_feature_rows = int(df.duplicated(subset=feature_cols).sum())

    descriptive_stats = df[feature_cols].describe().T.reset_index().rename(columns={"index": "Fitur"})

    target_counts = (
        df[target_col]
        .astype(str)
        .value_counts()
        .sort_index()
        .rename_axis("Komoditas")
        .reset_index(name="Jumlah Data")
    )
    target_counts["Persentase (%)"] = (
        (target_counts["Jumlah Data"] / n_rows) * 100
    ).round(2)

    correlation_matrix = df[feature_cols].corr(numeric_only=True)

    feature_ranges: dict[str, dict[str, float]] = {}
    for col in feature_cols:
        series = df[col].dropna()
        feature_ranges[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
        }

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "file_name": dataset_path.name if dataset_path else PREFERRED_DATASET_FILENAME,
        "file_size_bytes": int(file_size_bytes) if file_size_bytes is not None else None,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "n_classes": int(df[target_col].dropna().nunique()),
        "column_info": column_info_df,
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_feature_rows": duplicate_feature_rows,
        "descriptive_stats": descriptive_stats,
        "target_distribution": target_counts,
        "correlation_matrix": correlation_matrix,
        "feature_ranges": feature_ranges,
    }
