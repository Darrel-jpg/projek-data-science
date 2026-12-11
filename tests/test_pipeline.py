"""Pengujian otomatis untuk alur data, pelatihan model, visualisasi, rekomendasi, dan UI Streamlit."""

from pathlib import Path
import sys

import pytest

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
from src.train_model import train_and_evaluate
from src.visualizations import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_crop_profile_comparison,
    plot_feature_by_crop_boxplot,
    plot_feature_distribution,
    plot_feature_importance,
    plot_model_comparison,
    plot_target_distribution,
    plot_top_probabilities,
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


def test_training_pipeline_reproducible(tmp_path: Path):
    model_path = tmp_path / "best_model.joblib"
    eval_path = tmp_path / "evaluation_results.json"

    results = train_and_evaluate(
        model_output_path=model_path,
        eval_output_path=eval_path,
    )
    assert model_path.exists()
    assert eval_path.exists()
    assert len(results["model_results"]) == 3
    assert results["best_model_name"] == "Random Forest"
    assert results["n_rows_total"] == 2200
    assert len(results["crop_feature_profiles"]) == 22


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


def test_incompatible_model_rebuilds_cleanly(tmp_path: Path):
    import json

    model_path = tmp_path / "best_model.joblib"
    eval_path = tmp_path / "evaluation_results.json"

    # Simulasi artefak model yang gagal dimuat akibat perbedaan versi scikit-learn
    model_path.write_bytes(b"corrupt-or-incompatible-joblib")
    eval_path.write_text(
        json.dumps({"environment": {"scikit_learn_version": "0.0.0-mismatch"}}),
        encoding="utf-8",
    )

    model, eval_data = load_trained_artifacts(
        model_path=model_path,
        eval_path=eval_path,
        allow_rebuild_on_incompatible=True,
    )
    assert hasattr(model, "predict")
    assert eval_data["best_model_name"] == "Random Forest"
    assert "scikit_learn_version" in eval_data["environment"]


def test_visualizations_build_clean_figures():
    df, path = load_dataset()
    feature_cols, target_col = infer_schema(df)
    summary = explore_dataset(df, feature_cols, target_col, path)
    model, eval_data = load_trained_artifacts()

    assert plot_target_distribution(summary["target_distribution"]).data
    assert plot_feature_distribution(df, "N").data
    assert plot_feature_by_crop_boxplot(df, "N", target_col).data
    assert plot_correlation_heatmap(summary["correlation_matrix"]).data
    assert plot_model_comparison(eval_data["model_results"]).data

    best_entry = next(
        m for m in eval_data["model_results"] if m["model_name"] == eval_data["best_model_name"]
    )
    assert plot_confusion_matrix(
        best_entry["confusion_matrix"], eval_data["class_labels"], eval_data["best_model_name"]
    ).data
    assert plot_feature_importance(
        eval_data["feature_importance"]["records"],
        eval_data["feature_importance"]["method_label"],
    ).data

    sample = eval_data["sample_examples"][0]["values"]
    pred = predict_commodity(model, sample, feature_cols, top_k=3)
    assert plot_top_probabilities(pred["top_candidates"]).data
    crop = pred["predicted_crop"]
    assert plot_crop_profile_comparison(
        sample,
        eval_data["crop_feature_profiles"][crop],
        eval_data["train_feature_ranges"],
        feature_cols,
        crop,
    ).data


def test_streamlit_single_page_recommendation_flow():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Pastikan hanya satu halaman (tidak ada navigasi multi-halaman di sidebar)
    assert len(at.sidebar.radio) == 0

    # Pastikan seluruh input awal kosong (None) dan klik Prediksi menghasilkan validasi error
    for col in ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]:
        assert at.session_state[f"input_{col}"] is None

    pred_btn = next(b for b in at.button if b.label == "Prediksi Komoditas")
    pred_btn.click().run()
    assert not at.exception
    assert len(at.error) == 7
    assert at.session_state["prediction_output"] is None

    # Muat salah satu contoh sampel uji coba lalu prediksi
    sample_btn = next(b for b in at.button if b.label.startswith("Sampel:"))
    sample_btn.click().run()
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
