from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    EVALUATION_RESULTS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import infer_schema, load_dataset
from src.preprocessing import (
    audit_data_quality,
    build_model_pipelines,
    compute_feature_ranges,
    prepare_features_and_target,
    split_train_test,
)


def _compute_feature_importance(
    best_pipeline: Any,
    feature_cols: list[str],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int,
) -> dict[str, Any]:
    """Mengambil feature importance model terbaik atau fallback permutation importance."""
    classifier = best_pipeline.named_steps.get("classifier")
    if classifier is not None and hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
        records = [
            {"feature": col, "importance": float(val), "std": 0.0}
            for col, val in zip(feature_cols, importances)
        ]
        records.sort(key=lambda item: item["importance"], reverse=True)
        return {
            "supported": True,
            "method_type": "feature_importances",
            "method_label": "Feature Importance Berbasis Pohon (Mean Decrease in Impurity)",
            "records": records,
        }

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=random_state,
        scoring="f1_macro",
    )
    records = [
        {
            "feature": col,
            "importance": float(mean_val),
            "std": float(std_val),
        }
        for col, mean_val, std_val in zip(
            feature_cols, perm.importances_mean, perm.importances_std
        )
    ]
    records.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "supported": True,
        "method_type": "permutation_importance",
        "method_label": "Permutation Importance (Penurunan Macro F1 pada Test Set)",
        "records": records,
    }


def _extract_sample_examples(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
    max_examples: int = 3,
) -> list[dict[str, Any]]:
    """Mengambil contoh baris nyata dari data latih (bukan data buatan) untuk simulasi input."""
    train_df = X_train.copy()
    train_df["_target"] = y_train.values

    unique_crops = sorted(train_df["_target"].unique().tolist())
    if not unique_crops:
        return []

    if len(unique_crops) <= max_examples:
        selected_crops = unique_crops
    else:
        indices = np.linspace(0, len(unique_crops) - 1, max_examples, dtype=int)
        selected_crops = [unique_crops[i] for i in indices]

    examples: list[dict[str, Any]] = []
    for crop in selected_crops:
        subset = train_df[train_df["_target"] == crop][feature_cols]
        # Pilih baris nyata yang paling dekat dengan median kelas tersebut di data latih.
        norm_diff = ((subset - subset.median()) / (subset.std().replace(0, 1.0))).abs().sum(axis=1)
        rep_idx = norm_diff.idxmin()
        row_values = {col: round(float(subset.loc[rep_idx, col]), 2) for col in feature_cols}
        examples.append(
            {
                "label": str(crop),
                "values": row_values,
            }
        )
    return examples


def _compute_crop_feature_profiles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_cols: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """Menghitung profil kuartil dan rentang fitur per kelas komoditas dari data latih."""
    train_df = X_train.copy()
    train_df["_target"] = y_train.values

    profiles: dict[str, dict[str, dict[str, float]]] = {}
    for crop, group in train_df.groupby("_target"):
        profiles[str(crop)] = compute_feature_ranges(group, feature_cols)
    return profiles


def train_and_evaluate(
    dataset_path: Path | None = None,
    model_output_path: Path | None = None,
    eval_output_path: Path | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Menjalankan training seluruh model kandidat, evaluasi, dan penyimpanan model terbaik."""
    df, resolved_dataset_path = load_dataset(dataset_path)
    feature_cols, target_col = infer_schema(df)
    quality_audit = audit_data_quality(df, feature_cols, target_col)
    X, y = prepare_features_and_target(df, feature_cols, target_col)

    X_train, X_test, y_train, y_test, used_stratify = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )

    class_labels = sorted(y.unique().tolist())
    train_feature_ranges = compute_feature_ranges(X_train, feature_cols)
    dataset_feature_ranges = compute_feature_ranges(X, feature_cols)

    min_train_class_count = int(y_train.value_counts().min())
    effective_cv_folds = min(cv_folds, min_train_class_count)
    use_cv = effective_cv_folds >= 2
    cv_splitter = (
        StratifiedKFold(n_splits=effective_cv_folds, shuffle=True, random_state=random_state)
        if use_cv
        else None
    )

    pipelines = build_model_pipelines(random_state=random_state)
    model_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Any] = {}

    for model_name, pipeline in pipelines.items():
        cv_acc_mean = None
        cv_acc_std = None
        cv_f1_mean = None
        cv_f1_std = None

        if cv_splitter is not None:
            cv_scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv_splitter,
                scoring=["accuracy", "f1_macro"],
            )
            cv_acc_mean = float(np.mean(cv_scores["test_accuracy"]))
            cv_acc_std = float(np.std(cv_scores["test_accuracy"]))
            cv_f1_mean = float(np.mean(cv_scores["test_f1_macro"]))
            cv_f1_std = float(np.std(cv_scores["test_f1_macro"]))

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
        cls_report = classification_report(
            y_test,
            y_pred,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        )

        uses_scaler = "scaler" in pipeline.named_steps
        fitted_pipelines[model_name] = pipeline
        model_results.append(
            {
                "model_name": model_name,
                "uses_scaler": uses_scaler,
                "supports_predict_proba": bool(hasattr(pipeline, "predict_proba")),
                "cv_folds": effective_cv_folds if use_cv else 0,
                "cv_accuracy_mean": cv_acc_mean,
                "cv_accuracy_std": cv_acc_std,
                "cv_f1_macro_mean": cv_f1_mean,
                "cv_f1_macro_std": cv_f1_std,
                "test_accuracy": acc,
                "test_precision_macro": prec_macro,
                "test_recall_macro": rec_macro,
                "test_f1_macro": f1_macro,
                "confusion_matrix": cm,
                "classification_report": cls_report,
            }
        )

    # Pilih model terbaik terutama berdasarkan Macro F1-score pada test set,
    # dengan tie-breaker CV Macro F1 dan Accuracy.
    sorted_results = sorted(
        model_results,
        key=lambda item: (
            item["test_f1_macro"],
            item["cv_f1_macro_mean"] if item["cv_f1_macro_mean"] is not None else -1.0,
            item["test_accuracy"],
        ),
        reverse=True,
    )
    best_result = sorted_results[0]
    best_model_name = best_result["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]

    runner_up = sorted_results[1] if len(sorted_results) > 1 else None
    cv_text = (
        f" serta konsistensi validasi silang pada data latih "
        f"(CV Macro F1 = {best_result['cv_f1_macro_mean']:.4f} ± {best_result['cv_f1_macro_std']:.4f})"
        if best_result["cv_f1_macro_mean"] is not None
        else ""
    )
    runner_up_text = (
        f" dibandingkan kandidat berikutnya {runner_up['model_name']} "
        f"(Macro F1 = {runner_up['test_f1_macro']:.4f})."
        if runner_up is not None
        else "."
    )
    selection_reason = (
        f"Model {best_model_name} dipilih sebagai model terbaik karena memperoleh "
        f"Macro F1-score tertinggi pada test set ({best_result['test_f1_macro']:.4f}) "
        f"dengan Accuracy {best_result['test_accuracy']:.4f}, Precision (macro) "
        f"{best_result['test_precision_macro']:.4f}, dan Recall (macro) "
        f"{best_result['test_recall_macro']:.4f}{cv_text}{runner_up_text} "
        f"Macro F1-score diprioritaskan agar performa di seluruh {len(class_labels)} kelas "
        f"tanaman dievaluasi secara setara."
    )

    feature_importance = _compute_feature_importance(
        best_pipeline=best_pipeline,
        feature_cols=feature_cols,
        X_test=X_test,
        y_test=y_test,
        random_state=random_state,
    )

    sample_examples = _extract_sample_examples(X_train, y_train, feature_cols)
    crop_feature_profiles = _compute_crop_feature_profiles(X_train, y_train, feature_cols)

    target_model_path = model_output_path if model_output_path is not None else BEST_MODEL_PATH
    target_eval_path = eval_output_path if eval_output_path is not None else EVALUATION_RESULTS_PATH
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    target_eval_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, target_model_path)

    evaluation_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "dataset_file": resolved_dataset_path.name,
        "n_rows_total": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": float(test_size),
        "stratified_split": used_stratify,
        "random_state": int(random_state),
        "feature_cols": feature_cols,
        "target_col": target_col,
        "class_labels": class_labels,
        "data_quality_audit": quality_audit,
        "train_feature_ranges": train_feature_ranges,
        "dataset_feature_ranges": dataset_feature_ranges,
        "best_model_name": best_model_name,
        "selection_reason": selection_reason,
        "model_results": model_results,
        "feature_importance": feature_importance,
        "sample_examples": sample_examples,
        "crop_feature_profiles": crop_feature_profiles,
    }

    with target_eval_path.open("w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2, ensure_ascii=False)

    return evaluation_payload


def main() -> None:
    """Entry point CLI untuk menjalankan proses training dan evaluasi model."""
    results = train_and_evaluate()
    print("=== TRAINING & EVALUASI SELESAI ===")
    print(f"Dataset      : {results['dataset_file']} ({results['n_rows_total']} baris)")
    print(f"Split        : {results['n_train']} train / {results['n_test']} test (stratified={results['stratified_split']})")
    print(f"Jumlah kelas : {len(results['class_labels'])}")
    print("\nPerbandingan Model:")
    for item in results["model_results"]:
        cv_f1 = (
            f"{item['cv_f1_macro_mean']:.4f} ± {item['cv_f1_macro_std']:.4f}"
            if item["cv_f1_macro_mean"] is not None
            else "N/A"
        )
        print(
            f"- {item['model_name']}: "
            f"Test Acc={item['test_accuracy']:.4f} | "
            f"Macro Prec={item['test_precision_macro']:.4f} | "
            f"Macro Rec={item['test_recall_macro']:.4f} | "
            f"Macro F1={item['test_f1_macro']:.4f} | "
            f"CV Macro F1={cv_f1}"
        )
    print(f"\nModel terbaik: {results['best_model_name']}")
    print(f"Model disimpan ke: {BEST_MODEL_PATH}")
    print(f"Hasil evaluasi disimpan ke: {EVALUATION_RESULTS_PATH}")


if __name__ == "__main__":
    main()