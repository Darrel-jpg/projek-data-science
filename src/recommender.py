"""Modul inferensi, validasi rentang input, dan rekomendasi komoditas."""

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    EVALUATION_RESULTS_PATH,
    FEATURE_METADATA,
    get_feature_label,
)


class ModelNotAvailableError(FileNotFoundError):
    """Error ketika model tersimpan atau hasil evaluasi belum tersedia."""


class PredictionInputError(ValueError):
    """Error ketika input pengguna tidak lengkap atau tidak valid."""


def load_trained_artifacts(
    model_path: Path | None = None,
    eval_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Memuat pipeline model tersimpan (.joblib) dan metadata evaluasi (.json)."""
    resolved_model_path = model_path if model_path is not None else BEST_MODEL_PATH
    resolved_eval_path = eval_path if eval_path is not None else EVALUATION_RESULTS_PATH

    if not resolved_model_path.exists():
        raise ModelNotAvailableError(
            f"File model terlatih tidak ditemukan di '{resolved_model_path}'. "
            "Jalankan perintah training terlebih dahulu: python -m src.train_model"
        )

    if not resolved_eval_path.exists():
        raise ModelNotAvailableError(
            f"File hasil evaluasi tidak ditemukan di '{resolved_eval_path}'. "
            "Jalankan perintah training terlebih dahulu: python -m src.train_model"
        )

    try:
        model = joblib.load(resolved_model_path)
    except Exception as exc:
        raise ModelNotAvailableError(
            f"Gagal memuat file model '{resolved_model_path.name}': {exc}"
        ) from exc

    if not hasattr(model, "predict"):
        raise ModelNotAvailableError(
            f"Objek yang dimuat dari '{resolved_model_path.name}' tidak memiliki metode predict()."
        )

    try:
        with resolved_eval_path.open("r", encoding="utf-8") as f:
            eval_data = json.load(f)
    except Exception as exc:
        raise ModelNotAvailableError(
            f"Gagal membaca metadata evaluasi '{resolved_eval_path.name}': {exc}"
        ) from exc

    return model, eval_data


def validate_and_check_ranges(
    user_inputs: dict[str, float | None],
    feature_cols: list[str],
    train_ranges: dict[str, dict[str, float]],
) -> tuple[list[str], list[str]]:
    """Memvalidasi kelengkapan angka dan memberi peringatan jika nilai berada di luar rentang data latih."""
    errors: list[str] = []
    warnings: list[str] = []

    for col in feature_cols:
        label = get_feature_label(col)
        val = user_inputs.get(col)

        if val is None:
            errors.append(f"Nilai **{label}** wajib diisi sebelum melakukan prediksi.")
            continue

        try:
            numeric_val = float(val)
        except (TypeError, ValueError):
            errors.append(f"Nilai **{label}** harus berupa angka yang valid.")
            continue

        if math.isnan(numeric_val) or math.isinf(numeric_val):
            errors.append(f"Nilai **{label}** tidak boleh bernilai NaN atau tak terhingga.")
            continue

        meta = FEATURE_METADATA.get(col)
        phys_violations: list[str] = []
        if meta is not None:
            if meta["min_physical"] is not None and numeric_val < meta["min_physical"]:
                phys_violations.append(f"lebih kecil dari batas fisik minimum ({meta['min_physical']})")
            if meta["max_physical"] is not None and numeric_val > meta["max_physical"]:
                phys_violations.append(f"melebihi batas fisik maksimum ({meta['max_physical']})")

        ref = train_ranges.get(col)
        outside_train = False
        if ref is not None:
            min_val = ref["min"]
            max_val = ref["max"]
            if numeric_val < min_val or numeric_val > max_val:
                outside_train = True
                detail_phys = f" dan {', '.join(phys_violations)}" if phys_violations else ""
                warnings.append(
                    f"**{label}** bernilai **{numeric_val:.2f}**, berada di luar rentang data latih "
                    f"({min_val:.2f} – {max_val:.2f}){detail_phys}. "
                    "Nilai tidak diubah secara otomatis; prediksi bersifat ekstrapolasi."
                )

        if phys_violations and not outside_train:
            warnings.append(
                f"**{label}** bernilai **{numeric_val:.2f}**, {', '.join(phys_violations)}."
            )

    return errors, warnings


def predict_commodity(
    model: Any,
    user_inputs: dict[str, float],
    feature_cols: list[str],
    top_k: int = 3,
) -> dict[str, Any]:
    """Menghasilkan prediksi komoditas utama dan kandidat teratas jika model mendukung probabilitas."""
    missing = [col for col in feature_cols if user_inputs.get(col) is None]
    if missing:
        raise PredictionInputError(
            f"Input fitur belum lengkap: {', '.join(missing)}."
        )

    ordered_row = {col: float(user_inputs[col]) for col in feature_cols}
    input_df = pd.DataFrame([ordered_row], columns=feature_cols)

    predicted_label = str(model.predict(input_df)[0])

    supports_proba = hasattr(model, "predict_proba") and hasattr(model, "classes_")
    top_candidates: list[dict[str, Any]] = []

    if supports_proba:
        try:
            probs = model.predict_proba(input_df)[0]
            classes = [str(c) for c in model.classes_]
            paired = sorted(
                zip(classes, probs),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            limit = min(top_k, len(paired))
            top_candidates = [
                {"crop": crop_name, "score": float(score)}
                for crop_name, score in paired[:limit]
            ]
        except Exception:
            supports_proba = False
            top_candidates = []

    return {
        "predicted_crop": predicted_label,
        "supports_proba": supports_proba,
        "top_candidates": top_candidates,
        "input_used": ordered_row,
    }
