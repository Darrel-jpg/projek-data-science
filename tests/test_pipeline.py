"""Pengujian otomatis untuk alur data, pelatihan model, rekomendasi, dan aplikasi Streamlit."""

from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    DatasetNotFoundError,
    explore_dataset,
    infer_schema,
    load_dataset,
    resolve_dataset_path,
)
from src.preprocessing import (
    audit_data_quality,
    prepare_features_and_target,
    split_train_test,
)
from src.recommender import (
    ModelNotAvailableError,
    load_trained_artifacts,
    predict_commodity,
    validate_and_check_ranges,
)


def test_dataset_loading_and_schema():
    path = resolve_dataset_path()
    assert path.name == "Crop_recommendation.csv"

    df, resolved = load_dataset(path)
    assert resolved == path
    assert df.shape == (2200, 8)

    feature_cols, target_col = infer_schema(df)
    assert target_col == "label"
    assert feature_cols == ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    summary = explore_dataset(df, feature_cols, target_col, path)
    assert summary["n_classes"] == 22
    assert summary["total_missing"] == 0
    assert summary["duplicate_rows"] == 0


def test_missing_dataset_raises_friendly_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        resolve_dataset_path(tmp_path)


def test_preprocessing_and_stratified_split():
    df, _ = load_dataset()
    feature_cols, target_col = infer_schema(df)
    audit = audit_data_quality(df, feature_cols, target_col)
    assert audit["total_missing"] == 0

    X, y = prepare_features_and_target(df, feature_cols, target_col)
    assert target_col not in X.columns

    X_train, X_test, y_train, y_test, stratified = split_train_test(X, y)
    assert stratified is True
    assert len(X_train) == 1760
    assert len(X_test) == 440
    assert y_train.nunique() == 22
    assert y_test.nunique() == 22


def test_trained_model_artifacts_and_prediction():
    model, eval_data = load_trained_artifacts()
    feature_cols = eval_data["feature_cols"]
    train_ranges = eval_data["train_feature_ranges"]

    assert eval_data["best_model_name"] == "Random Forest"
    assert len(eval_data["model_results"]) >= 3

    sample = eval_data["sample_examples"][0]
    errors, warnings = validate_and_check_ranges(sample["values"], feature_cols, train_ranges)
    assert errors == []
    assert warnings == []

    prediction = predict_commodity(model, sample["values"], feature_cols, top_k=3)
    assert prediction["predicted_crop"] in eval_data["class_labels"]
    assert prediction["supports_proba"] is True
    assert len(prediction["top_candidates"]) == 3


def test_out_of_range_and_missing_input_validation():
    _, eval_data = load_trained_artifacts()
    feature_cols = eval_data["feature_cols"]
    train_ranges = eval_data["train_feature_ranges"]

    incomplete = {col: None for col in feature_cols}
    errors, _ = validate_and_check_ranges(incomplete, feature_cols, train_ranges)
    assert len(errors) == len(feature_cols)

    out_of_range = {
        "N": -5.0,
        "P": 50.0,
        "K": 50.0,
        "temperature": 25.0,
        "humidity": 120.0,
        "ph": 15.0,
        "rainfall": 100.0,
    }
    errors2, warnings2 = validate_and_check_ranges(out_of_range, feature_cols, train_ranges)
    assert errors2 == []
    assert len(warnings2) == 3


def test_missing_model_raises_friendly_error(tmp_path: Path):
    with pytest.raises(ModelNotAvailableError):
        load_trained_artifacts(
            model_path=tmp_path / "missing.joblib",
            eval_path=tmp_path / "missing.json",
        )


def test_streamlit_app_all_pages_and_recommendation_flow():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Klik tombol navigasi dari Beranda menuju Rekomendasi Komoditas
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "Rekomendasi Komoditas"

    # Pastikan input awal kosong (None) dan klik Prediksi menghasilkan validasi error
    for col in ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]:
        assert at.session_state[f"input_{col}"] is None

    pred_btn = next(b for b in at.button if b.label == "Prediksi Komoditas")
    pred_btn.click().run()
    assert not at.exception
    assert len(at.error) == 7

    # Muat contoh input uji coba lalu prediksi
    load_sample_btn = next(b for b in at.button if b.label == "Muat Contoh Input")
    load_sample_btn.click().run()
    assert not at.exception
    assert at.session_state["input_N"] is not None

    pred_btn = next(b for b in at.button if b.label == "Prediksi Komoditas")
    pred_btn.click().run()
    assert not at.exception
    assert len(at.error) == 0
    assert at.session_state["prediction_output"] is not None

    # Uji peringatan di luar rentang data latih tanpa mengubah nilai input pengguna
    at.number_input[0].set_value(999.0).run()
    pred_btn = next(b for b in at.button if b.label == "Prediksi Komoditas")
    pred_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert at.session_state["input_N"] == 999.0

    # Uji tombol Reset Formulir
    reset_btn = next(b for b in at.button if b.label == "Reset Formulir")
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["input_N"] is None
    assert at.session_state["prediction_output"] is None

    # Uji halaman Eksplorasi Dataset, Evaluasi Model, dan Tentang Sistem
    for page_name in ["Eksplorasi Dataset", "Evaluasi Model", "Tentang Sistem"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
