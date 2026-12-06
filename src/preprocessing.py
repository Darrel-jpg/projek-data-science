"""Modul persiapan data, audit kualitas data, dan pembangunan pipeline ML."""

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURE_METADATA, RANDOM_STATE, TEST_SIZE
from src.data_loader import DatasetValidationError


def audit_data_quality(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> dict[str, Any]:
    """Memeriksa missing values, duplikasi, dan kewajaran nilai fitur tanpa menghapus baris otomatis."""
    missing_per_col = {col: int(df[col].isna().sum()) for col in [*feature_cols, target_col]}
    duplicate_rows = int(df.duplicated().sum())

    anomalies: list[dict[str, Any]] = []
    for col in feature_cols:
        series = df[col].dropna()
        zero_count = int((series == 0).sum())
        neg_count = int((series < 0).sum())

        meta = FEATURE_METADATA.get(col)
        out_of_physical = 0
        if meta is not None:
            min_phys = meta["min_physical"]
            max_phys = meta["max_physical"]
            if min_phys is not None:
                out_of_physical += int((series < min_phys).sum())
            if max_phys is not None:
                out_of_physical += int((series > max_phys).sum())

        anomalies.append(
            {
                "Fitur": col,
                "Nilai Kosong": int(df[col].isna().sum()),
                "Nilai Nol": zero_count,
                "Nilai Negatif": neg_count,
                "Di Luar Batas Fisik": out_of_physical,
            }
        )

    return {
        "total_rows": int(len(df)),
        "missing_per_col": missing_per_col,
        "total_missing": int(sum(missing_per_col.values())),
        "duplicate_rows": duplicate_rows,
        "feature_audit": anomalies,
        "notes": (
            "Baris dengan nilai N = 0 dipertahankan karena merupakan bagian dari distribusi "
            "data asli dan tidak ditemukan missing values ataupun duplikasi baris."
            if int(sum(missing_per_col.values())) == 0 and duplicate_rows == 0
            else "Pemeriksaan kualitas data telah dilakukan sebelum pemisahan train-test."
        ),
    }


def prepare_features_and_target(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Memisahkan fitur (X) dan target (y) serta memvalidasi tipe numerik fitur."""
    missing_cols = [c for c in [*feature_cols, target_col] if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Kolom wajib tidak ditemukan pada dataset: {', '.join(missing_cols)}."
        )

    if target_col in feature_cols:
        raise DatasetValidationError(
            f"Kolom target '{target_col}' tidak boleh masuk ke daftar fitur input."
        )

    clean_df = df.dropna(subset=[target_col]).copy()
    if clean_df.empty:
        raise DatasetValidationError(
            "Tidak ada baris valid yang memiliki nilai target."
        )

    X = clean_df[feature_cols].copy()
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(X[col]):
            raise DatasetValidationError(
                f"Fitur '{col}' bertipe '{X[col].dtype}', seharusnya bertipe numerik."
            )

    y = clean_df[target_col].astype(str).str.strip()
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, bool]:
    """Membagi data menjadi train dan test set dengan stratifikasi jika jumlah sampel per kelas mencukupi."""
    min_class_count = int(y.value_counts().min())
    use_stratify = min_class_count >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y if use_stratify else None,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, use_stratify


def compute_feature_ranges(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, dict[str, float]]:
    """Menghitung rentang statistik (min, max, mean, median) untuk setiap fitur numerik."""
    ranges: dict[str, dict[str, float]] = {}
    for col in feature_cols:
        series = df[col].dropna()
        ranges[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "q25": float(series.quantile(0.25)),
            "q75": float(series.quantile(0.75)),
            "std": float(series.std()),
        }
    return ranges


def build_model_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Membangun pipeline preprocessing dan model untuk menghindari data leakage."""
    return {
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", DecisionTreeClassifier(random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "K-Nearest Neighbors (KNN)": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }
