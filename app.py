"""Aplikasi web interaktif Sistem Rekomendasi Komoditas Pertanian berbasis Streamlit."""

import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly
import sklearn
import streamlit as st

from src.config import (
    FEATURE_METADATA,
    get_crop_display_name,
    get_feature_label,
)
from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    explore_dataset,
    infer_schema,
    load_dataset,
)
from src.recommender import (
    ModelNotAvailableError,
    PredictionInputError,
    load_trained_artifacts,
    predict_commodity,
    validate_and_check_ranges,
)
from src.visualizations import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_by_crop_boxplot,
    plot_feature_distribution,
    plot_feature_importance,
    plot_model_comparison,
    plot_target_distribution,
    plot_top_probabilities,
)

PAGES = [
    "Beranda",
    "Rekomendasi Komoditas",
    "Eksplorasi Dataset",
    "Evaluasi Model",
    "Tentang Sistem",
]


def inject_custom_styles() -> None:
    """Menambahkan styling CSS profesional bertema hijau agrikultur."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }
            .hero-banner {
                background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 100%);
                color: #FFFFFF;
                padding: 1.75rem 2rem;
                border-radius: 14px;
                margin-bottom: 1.5rem;
                box-shadow: 0 6px 18px rgba(27, 94, 32, 0.14);
            }
            .hero-banner h1 {
                color: #FFFFFF;
                font-size: 1.9rem;
                font-weight: 700;
                margin: 0 0 0.5rem 0;
                line-height: 1.25;
            }
            .hero-banner p {
                color: #E8F5E9;
                font-size: 1.0rem;
                margin: 0;
                line-height: 1.55;
            }
            .info-card {
                background-color: #FFFFFF;
                border: 1px solid #D7E6DC;
                border-radius: 12px;
                padding: 1.2rem 1.3rem;
                height: 100%;
                box-shadow: 0 2px 8px rgba(27, 42, 34, 0.04);
            }
            .info-card h4 {
                color: #1B5E20;
                margin-top: 0;
                margin-bottom: 0.45rem;
                font-size: 1.02rem;
            }
            .info-card p, .info-card li {
                color: #2E3D34;
                font-size: 0.93rem;
                line-height: 1.5;
            }
            .flow-step {
                background-color: #FFFFFF;
                border: 1px solid #CFE2D5;
                border-left: 5px solid #2E7D32;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                height: 100%;
            }
            .flow-step-num {
                color: #2E7D32;
                font-weight: 700;
                font-size: 0.85rem;
                margin-bottom: 0.25rem;
            }
            .flow-step-title {
                color: #1B2A22;
                font-weight: 700;
                font-size: 1.02rem;
                margin-bottom: 0.35rem;
            }
            .flow-step-desc {
                color: #415449;
                font-size: 0.9rem;
                margin: 0;
            }
            .prediction-card {
                background-color: #F1F8F3;
                border: 2px solid #2E7D32;
                border-radius: 14px;
                padding: 1.5rem 1.75rem;
                margin-top: 0.75rem;
                margin-bottom: 1rem;
            }
            .prediction-kicker {
                color: #2E7D32;
                font-size: 0.9rem;
                font-weight: 600;
                margin-bottom: 0.25rem;
            }
            .prediction-value {
                color: #1B5E20;
                font-size: 2rem;
                font-weight: 800;
                margin: 0 0 0.4rem 0;
            }
            .section-heading {
                color: #1B5E20;
                font-size: 1.2rem;
                font-weight: 700;
                margin-top: 1.4rem;
                margin-bottom: 0.75rem;
                border-bottom: 2px solid #E1EFE5;
                padding-bottom: 0.35rem;
            }
            .sidebar-status {
                background-color: #FFFFFF;
                border: 1px solid #D7E6DC;
                border-radius: 10px;
                padding: 0.85rem 1rem;
                font-size: 0.88rem;
                color: #26382E;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_dataset_bundle() -> dict[str, Any]:
    """Memuat dan mengeksplorasi dataset lokal sekali per cache."""
    df, dataset_path = load_dataset()
    feature_cols, target_col = infer_schema(df)
    summary = explore_dataset(df, feature_cols, target_col, dataset_path)
    return {
        "df": df,
        "dataset_path": dataset_path,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "summary": summary,
    }


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Memuat model tersimpan dan hasil evaluasi dari disk."""
    return load_trained_artifacts()


def _navigate_to(page_name: str) -> None:
    """Callback navigasi halaman yang aman untuk session_state Streamlit."""
    st.session_state["current_page"] = page_name


def _reset_recommendation_form(feature_cols: list[str]) -> None:
    """Mengosongkan seluruh input formulir rekomendasi dan hasil prediksi."""
    for col in feature_cols:
        st.session_state[f"input_{col}"] = None
    st.session_state["prediction_output"] = None
    st.session_state["prediction_warnings"] = []
    st.session_state["prediction_errors"] = []


def _apply_sample_example(example_values: dict[str, float], feature_cols: list[str]) -> None:
    """Mengisi formulir menggunakan contoh baris nyata dari data latih."""
    for col in feature_cols:
        st.session_state[f"input_{col}"] = float(example_values[col])
    st.session_state["prediction_output"] = None
    st.session_state["prediction_warnings"] = []
    st.session_state["prediction_errors"] = []


def render_home_page(
    dataset_bundle: dict[str, Any] | None,
    dataset_error: str | None,
    model_bundle: tuple[Any, dict[str, Any]] | None,
    model_error: str | None,
) -> None:
    """Halaman 1 — Beranda."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Sistem Rekomendasi Komoditas Pertanian</h1>
            <p>
                Aplikasi berbasis Machine Learning untuk membantu menentukan komoditas tanaman yang
                sesuai berdasarkan karakteristik unsur tanah dan kondisi lingkungan menggunakan
                klasifikasi multiclass pada data lokal.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_btn, col_note = st.columns([1.2, 2.8], vertical_alignment="center")
    with col_btn:
        st.button(
            "Mulai Rekomendasi Komoditas",
            type="primary",
            use_container_width=True,
            on_click=_navigate_to,
            args=("Rekomendasi Komoditas",),
        )
    with col_note:
        st.caption(
            "Masukkan nilai karakteristik lahan untuk memperoleh rekomendasi komoditas berbasis model terlatih."
        )

    st.markdown('<div class="section-heading">Alur Kerja Sistem</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="flow-step">
                <div class="flow-step-num">Tahap 1</div>
                <div class="flow-step-title">Input Kondisi Lahan</div>
                <p class="flow-step-desc">
                    Pengguna memasukkan nilai fitur tanah dan lingkungan sesuai kondisi yang diamati.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="flow-step">
                <div class="flow-step-num">Tahap 2</div>
                <div class="flow-step-title">Pemrosesan Machine Learning</div>
                <p class="flow-step-desc">
                    Data divalidasi dan diproses melalui Pipeline terlatih tanpa melatih ulang model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="flow-step">
                <div class="flow-step-num">Tahap 3</div>
                <div class="flow-step-title">Rekomendasi Komoditas</div>
                <p class="flow-step-desc">
                    Sistem menampilkan komoditas utama beserta skor probabilitas model jika tersedia.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Pemahaman Masalah dan Batasan (Business Understanding)</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Masalah & Tujuan Sistem</h4>
                <p>
                    Penentuan jenis komoditas yang sesuai dengan kondisi tanah dan iklim mikro sering
                    kali sulit dilakukan secara cepat tanpa acuan data terstruktur. Sistem ini bertujuan
                    menyediakan <strong>rekomendasi awal berbasis data</strong> melalui pemodelan
                    klasifikasi multiclass.
                </p>
                <p>
                    <strong>Calon pengguna:</strong> petani, penyuluh pertanian, atau pihak yang membantu
                    perencanaan budidaya awal.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Batasan Penggunaan</h4>
                <ul>
                    <li>Hasil prediksi hanya mencerminkan pola pada dataset yang digunakan saat pelatihan model.</li>
                    <li>Rekomendasi <strong>bukan jaminan</strong> keberhasilan panen maupun keuntungan usaha tani.</li>
                    <li>Sistem <strong>tidak menggantikan</strong> uji laboratorium tanah atau konsultasi langsung dengan ahli agronomi setempat.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Ringkasan Dataset Aktual</div>', unsafe_allow_html=True)
    if dataset_error or dataset_bundle is None:
        st.error(dataset_error or "Dataset lokal belum dapat dimuat.")
    else:
        summary = dataset_bundle["summary"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Jumlah Baris Data", f"{summary['n_rows']:,}")
        d2.metric("Jumlah Fitur Input", f"{len(summary['feature_cols'])}")
        d3.metric("Jumlah Jenis Komoditas", f"{summary['n_classes']}")
        d4.metric("Missing / Duplikasi", f"{summary['total_missing']} / {summary['duplicate_rows']}")
        st.caption(
            f"Sumber data lokal: `{summary['file_name']}` | Target klasifikasi: `{summary['target_col']}`."
        )

    st.markdown('<div class="section-heading">Ringkasan Model Terbaik</div>', unsafe_allow_html=True)
    if model_error or model_bundle is None:
        st.warning(
            model_error
            or "Model belum tersedia. Jalankan `python -m src.train_model` untuk melatih dan menyimpan model."
        )
    else:
        _, eval_data = model_bundle
        best_name = eval_data["best_model_name"]
        best_metrics = next(
            (m for m in eval_data["model_results"] if m["model_name"] == best_name),
            None,
        )
        if best_metrics is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model Terpilih", best_name)
            m2.metric("Test Accuracy", f"{best_metrics['test_accuracy']:.4f}")
            m3.metric("Macro F1-score (Test)", f"{best_metrics['test_f1_macro']:.4f}")
            cv_val = best_metrics.get("cv_f1_macro_mean")
            m4.metric(
                f"CV Macro F1 ({best_metrics.get('cv_folds', 0)}-Fold)",
                f"{cv_val:.4f}" if cv_val is not None else "N/A",
            )
            st.info(eval_data["selection_reason"])


def render_recommendation_page(
    model_bundle: tuple[Any, dict[str, Any]] | None,
    model_error: str | None,
) -> None:
    """Halaman 2 — Rekomendasi Komoditas."""
    st.title("Rekomendasi Komoditas")
    st.write(
        "Masukkan seluruh nilai karakteristik tanah dan kondisi lingkungan di bawah ini, lalu klik "
        "**Prediksi Komoditas**. Seluruh kolom dimulai dalam keadaan kosong agar tidak memicu asumsi nilai bawaan."
    )

    if model_error or model_bundle is None:
        st.error(
            model_error
            or "Model belum tersedia. Jalankan `python -m src.train_model` terlebih dahulu."
        )
        return

    model, eval_data = model_bundle
    feature_cols: list[str] = eval_data["feature_cols"]
    train_ranges: dict[str, dict[str, float]] = eval_data["train_feature_ranges"]
    sample_examples: list[dict[str, Any]] = eval_data.get("sample_examples", [])

    for col in feature_cols:
        if f"input_{col}" not in st.session_state:
            st.session_state[f"input_{col}"] = None

    if "prediction_output" not in st.session_state:
        st.session_state["prediction_output"] = None
    if "prediction_warnings" not in st.session_state:
        st.session_state["prediction_warnings"] = []
    if "prediction_errors" not in st.session_state:
        st.session_state["prediction_errors"] = []

    if sample_examples:
        with st.expander("Contoh Input Uji Coba (Sampel Data Latih, Bukan Rekomendasi Nyata)"):
            st.caption(
                "Fitur ini hanya mengisi angka dari satu baris sampel data latih untuk memudahkan pengujian sistem."
            )
            ex_col1, ex_col2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
            example_labels = [
                f"Contoh sampel berlabel '{get_crop_display_name(ex['label'])}'"
                for ex in sample_examples
            ]
            with ex_col1:
                selected_idx = st.selectbox(
                    "Pilih contoh data uji coba",
                    options=list(range(len(sample_examples))),
                    format_func=lambda idx: example_labels[idx],
                )
            with ex_col2:
                chosen_example = sample_examples[selected_idx]["values"]
                st.button(
                    "Muat Contoh Input",
                    use_container_width=True,
                    on_click=_apply_sample_example,
                    args=(chosen_example, feature_cols),
                )

    st.markdown('<div class="section-heading">Formulir Karakteristik Lahan dan Lingkungan</div>', unsafe_allow_html=True)

    grid_cols = st.columns(2)
    for idx, col in enumerate(feature_cols):
        meta = FEATURE_METADATA.get(col)
        label = get_feature_label(col)
        ref = train_ranges.get(col, {})
        min_ref = ref.get("min")
        max_ref = ref.get("max")
        step_val = float(meta["step"]) if meta else 0.1
        desc = meta["description"] if meta else f"Nilai numerik fitur {col}."
        range_hint = (
            f"Rentang data latih: {min_ref:.2f} – {max_ref:.2f}"
            if min_ref is not None and max_ref is not None
            else "Masukkan nilai numerik"
        )

        with grid_cols[idx % 2]:
            st.number_input(
                label=label,
                key=f"input_{col}",
                step=step_val,
                format="%.2f",
                placeholder=range_hint,
                help=f"{desc} ({range_hint})",
            )
            st.caption(f"{desc} | {range_hint}")

    st.caption(
        "Catatan satuan: file dataset lokal tidak mencantumkan satuan untuk N, P, dan K sehingga ditampilkan tanpa satuan. "
        "Jika nilai yang Anda masukkan berada di luar rentang data latih, sistem akan memberi peringatan tanpa mengubah nilai Anda."
    )

    btn_col1, btn_col2, _ = st.columns([1.2, 1.0, 2.0])
    with btn_col1:
        predict_clicked = st.button("Prediksi Komoditas", type="primary", use_container_width=True)
    with btn_col2:
        st.button(
            "Reset Formulir",
            use_container_width=True,
            on_click=_reset_recommendation_form,
            args=(feature_cols,),
        )

    if predict_clicked:
        user_inputs = {col: st.session_state.get(f"input_{col}") for col in feature_cols}
        errors, warnings = validate_and_check_ranges(user_inputs, feature_cols, train_ranges)

        st.session_state["prediction_errors"] = errors
        st.session_state["prediction_warnings"] = warnings

        if errors:
            st.session_state["prediction_output"] = None
        else:
            try:
                clean_inputs = {col: float(user_inputs[col]) for col in feature_cols}
                result = predict_commodity(model, clean_inputs, feature_cols, top_k=3)
                st.session_state["prediction_output"] = result
            except PredictionInputError as exc:
                st.session_state["prediction_errors"] = [str(exc)]
                st.session_state["prediction_output"] = None
            except Exception as exc:
                st.session_state["prediction_errors"] = [
                    f"Terjadi kendala saat menjalankan prediksi model: {exc}"
                ]
                st.session_state["prediction_output"] = None

    if st.session_state["prediction_errors"]:
        for err in st.session_state["prediction_errors"]:
            st.error(err)

    if st.session_state["prediction_warnings"]:
        for warn in st.session_state["prediction_warnings"]:
            st.warning(warn)

    output = st.session_state.get("prediction_output")
    if output is not None:
        predicted_crop = output["predicted_crop"]
        display_crop = get_crop_display_name(predicted_crop)

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-kicker">Hasil Rekomendasi Utama ({eval_data['best_model_name']})</div>
                <div class="prediction-value">{display_crop}</div>
                <p style="margin:0; color:#2E3D34; font-size:0.93rem;">
                    Rekomendasi ini dihasilkan berdasarkan kemiripan pola input Anda dengan data latih pada
                    dataset lokal <code>{eval_data['dataset_file']}</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if output["supports_proba"] and output["top_candidates"]:
            st.subheader("Tiga Kandidat Komoditas Teratas (Skor Probabilitas Model)")
            st.caption(
                "Nilai di bawah ini adalah **skor/probabilitas prediksi model**, bukan kepastian bahwa tanaman "
                "pasti tumbuh optimal di lapangan."
            )

            cand_col1, cand_col2 = st.columns([1.15, 1.35])
            with cand_col1:
                cand_rows = [
                    {
                        "Peringkat": idx + 1,
                        "Komoditas": get_crop_display_name(item["crop"]),
                        "Skor Probabilitas Model": f"{item['score'] * 100:.2f}%",
                    }
                    for idx, item in enumerate(output["top_candidates"])
                ]
                st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)
            with cand_col2:
                fig_prob = plot_top_probabilities(output["top_candidates"])
                st.plotly_chart(fig_prob, use_container_width=True)
        else:
            st.info(
                "Model aktif tidak menyediakan skor probabilitas (`predict_proba`), sehingga sistem hanya "
                "menampilkan hasil prediksi kelas utama."
            )

        with st.expander("Ringkasan Input Pengguna vs Rentang Data Latih"):
            comp_rows = []
            for col in feature_cols:
                val = output["input_used"][col]
                ref = train_ranges[col]
                status = "Dalam rentang latih"
                if val < ref["min"] or val > ref["max"]:
                    status = "Di luar rentang latih (ekstrapolasi)"
                comp_rows.append(
                    {
                        "Fitur": get_feature_label(col),
                        "Nilai Input": round(val, 2),
                        "Min Latih": round(ref["min"], 2),
                        "Median Latih": round(ref["median"], 2),
                        "Max Latih": round(ref["max"], 2),
                        "Status": status,
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        st.info(
            "Disclaimer: Akurasi dan relevansi rekomendasi sangat bergantung pada kualitas, cakupan "
            "kondisi lahan, serta pola pada dataset historis. Gunakan hasil ini sebagai referensi awal, "
            "bukan pengganti konsultasi ahli pertanian."
        )


def render_eda_page(
    dataset_bundle: dict[str, Any] | None,
    dataset_error: str | None,
) -> None:
    """Halaman 3 — Eksplorasi Dataset."""
    st.title("Eksplorasi Dataset")
    if dataset_error or dataset_bundle is None:
        st.error(dataset_error or "Dataset lokal gagal dimuat.")
        return

    df: pd.DataFrame = dataset_bundle["df"]
    feature_cols: list[str] = dataset_bundle["feature_cols"]
    target_col: str = dataset_bundle["target_col"]
    summary: dict[str, Any] = dataset_bundle["summary"]

    st.write(
        f"Seluruh ringkasan dan grafik pada halaman ini dihitung langsung dari dataset lokal `{summary['file_name']}`."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Jumlah Baris", f"{summary['n_rows']:,}")
    m2.metric("Jumlah Kolom", f"{summary['n_cols']}")
    m3.metric("Jumlah Kelas Target", f"{summary['n_classes']}")
    m4.metric("Total Missing Values", f"{summary['total_missing']}")
    m5.metric("Baris Duplikat", f"{summary['duplicate_rows']}")

    if summary["file_size_bytes"] is not None:
        st.caption(f"Ukuran file dataset: {summary['file_size_bytes'] / 1024:.2f} KB")

    st.markdown('<div class="section-heading">Pratinjau Data Awal</div>', unsafe_allow_html=True)
    n_preview = st.slider("Jumlah baris pratinjau", min_value=5, max_value=50, value=10, step=5)
    st.dataframe(df.head(n_preview), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-heading">Informasi Kolom, Tipe Data, dan Missing Values</div>', unsafe_allow_html=True)
        st.dataframe(summary["column_info"], use_container_width=True, hide_index=True)
    with c2:
        st.markdown('<div class="section-heading">Statistik Deskriptif Fitur Numerik</div>', unsafe_allow_html=True)
        stats_df = summary["descriptive_stats"].copy()
        num_cols_stats = [c for c in stats_df.columns if c != "Fitur"]
        stats_df[num_cols_stats] = stats_df[num_cols_stats].round(2)
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Distribusi Kelas Tanaman (Target)</div>', unsafe_allow_html=True)
    t1, t2 = st.columns([1.45, 1.0])
    with t1:
        fig_target = plot_target_distribution(summary["target_distribution"])
        st.plotly_chart(fig_target, use_container_width=True)
    with t2:
        dist_display = summary["target_distribution"].copy()
        dist_display["Padanan Indonesia"] = dist_display["Komoditas"].map(
            lambda c: get_crop_display_name(c)
        )
        st.dataframe(
            dist_display[["Komoditas", "Padanan Indonesia", "Jumlah Data", "Persentase (%)"]],
            use_container_width=True,
            hide_index=True,
            height=540,
        )

    st.markdown('<div class="section-heading">Eksplorasi Distribusi Fitur Numerik</div>', unsafe_allow_html=True)
    selected_feature = st.selectbox(
        "Pilih fitur numerik untuk diinspeksi",
        options=feature_cols,
        format_func=get_feature_label,
    )
    e1, e2 = st.columns(2)
    with e1:
        st.plotly_chart(plot_feature_distribution(df, selected_feature), use_container_width=True)
    with e2:
        st.plotly_chart(
            plot_feature_by_crop_boxplot(df, selected_feature, target_col),
            use_container_width=True,
        )

    st.markdown('<div class="section-heading">Korelasi Antar Fitur Numerik</div>', unsafe_allow_html=True)
    st.plotly_chart(
        plot_correlation_heatmap(summary["correlation_matrix"]),
        use_container_width=True,
    )


def render_evaluation_page(
    model_bundle: tuple[Any, dict[str, Any]] | None,
    model_error: str | None,
) -> None:
    """Halaman 4 — Evaluasi Model."""
    st.title("Evaluasi Model")

    if model_error or model_bundle is None:
        st.error(
            model_error
            or "Hasil evaluasi belum tersedia. Jalankan `python -m src.train_model` terlebih dahulu."
        )
        return

    _, eval_data = model_bundle
    model_results: list[dict[str, Any]] = eval_data["model_results"]
    best_model_name: str = eval_data["best_model_name"]
    class_labels: list[str] = eval_data["class_labels"]

    st.write(
        f"Evaluasi dilakukan pada pembagian data latih **{eval_data['n_train']} baris** dan data uji "
        f"**{eval_data['n_test']} baris** (stratifikasi: {'Ya' if eval_data['stratified_split'] else 'Tidak'}, "
        f"`random_state={eval_data['random_state']}`)."
    )

    best_entry = next(m for m in model_results if m["model_name"] == best_model_name)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Model Terbaik", best_model_name)
    s2.metric("Test Accuracy", f"{best_entry['test_accuracy']:.4f}")
    s3.metric("Test Macro Precision", f"{best_entry['test_precision_macro']:.4f}")
    s4.metric("Test Macro F1-score", f"{best_entry['test_f1_macro']:.4f}")

    st.markdown('<div class="section-heading">Tabel Perbandingan Model</div>', unsafe_allow_html=True)
    table_rows = []
    for item in model_results:
        cv_acc = (
            f"{item['cv_accuracy_mean']:.4f} ± {item['cv_accuracy_std']:.4f}"
            if item.get("cv_accuracy_mean") is not None
            else "N/A"
        )
        cv_f1 = (
            f"{item['cv_f1_macro_mean']:.4f} ± {item['cv_f1_macro_std']:.4f}"
            if item.get("cv_f1_macro_mean") is not None
            else "N/A"
        )
        table_rows.append(
            {
                "Model": item["model_name"],
                "StandardScaler": "Ya (Pipeline)" if item["uses_scaler"] else "Tidak wajib",
                f"CV Accuracy ({item['cv_folds']}-Fold)": cv_acc,
                f"CV Macro F1 ({item['cv_folds']}-Fold)": cv_f1,
                "Test Accuracy": round(item["test_accuracy"], 4),
                "Test Precision (Macro)": round(item["test_precision_macro"], 4),
                "Test Recall (Macro)": round(item["test_recall_macro"], 4),
                "Test F1-score (Macro)": round(item["test_f1_macro"], 4),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Alasan Pemilihan Model Terbaik</div>', unsafe_allow_html=True)
    st.success(eval_data["selection_reason"])

    st.markdown('<div class="section-heading">Grafik Perbandingan Accuracy dan Macro F1-score</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_model_comparison(model_results), use_container_width=True)

    st.markdown('<div class="section-heading">Confusion Matrix Model Terbaik</div>', unsafe_allow_html=True)
    st.plotly_chart(
        plot_confusion_matrix(best_entry["confusion_matrix"], class_labels, best_model_name),
        use_container_width=True,
    )

    st.markdown('<div class="section-heading">Classification Report per Kelas</div>', unsafe_allow_html=True)
    selected_report_model = st.selectbox(
        "Pilih model untuk melihat Classification Report",
        options=[m["model_name"] for m in model_results],
        index=[m["model_name"] for m in model_results].index(best_model_name),
    )
    selected_entry = next(m for m in model_results if m["model_name"] == selected_report_model)
    raw_report = selected_entry["classification_report"]

    report_rows = []
    for label_key in [*class_labels, "macro avg", "weighted avg"]:
        if label_key in raw_report and isinstance(raw_report[label_key], dict):
            metrics = raw_report[label_key]
            report_rows.append(
                {
                    "Kelas / Ringkasan": label_key,
                    "Precision": round(float(metrics["precision"]), 4),
                    "Recall": round(float(metrics["recall"]), 4),
                    "F1-score": round(float(metrics["f1-score"]), 4),
                    "Support": int(metrics["support"]),
                }
            )
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

    fi_info = eval_data.get("feature_importance", {})
    if fi_info.get("supported") and fi_info.get("records"):
        st.markdown('<div class="section-heading">Feature Importance Model Terbaik</div>', unsafe_allow_html=True)
        fi_col1, fi_col2 = st.columns([1.5, 1.0])
        with fi_col1:
            st.plotly_chart(
                plot_feature_importance(fi_info["records"], fi_info["method_label"]),
                use_container_width=True,
            )
        with fi_col2:
            fi_df = pd.DataFrame(fi_info["records"]).copy()
            fi_df["Fitur"] = fi_df["feature"].map(get_feature_label)
            fi_df["Kontribusi Relatif"] = fi_df["importance"].round(4)
            st.dataframe(fi_df[["Fitur", "Kontribusi Relatif"]], use_container_width=True, hide_index=True)
            st.info(
                "Catatan interpretasi: Feature importance hanya menunjukkan kontribusi relatif fitur "
                "terhadap keputusan prediksi model pada dataset ini, dan **bukan bukti hubungan sebab-akibat**."
            )


def render_about_page(
    dataset_bundle: dict[str, Any] | None,
    model_bundle: tuple[Any, dict[str, Any]] | None,
) -> None:
    """Halaman 5 — Tentang Sistem."""
    st.title("Tentang Sistem")

    st.markdown('<div class="section-heading">Tujuan dan Ruang Lingkup</div>', unsafe_allow_html=True)
    st.write(
        "Sistem ini dikembangkan untuk menyediakan rekomendasi awal komoditas pertanian berbasis "
        "pembelajaran mesin (*multiclass classification*) dari data karakteristik tanah dan kondisi lingkungan. "
        "Website terhubung langsung dengan pipeline model terlatih (`Joblib`) dan membaca data aktual dari folder `dataset/`."
    )

    st.markdown('<div class="section-heading">Tahapan Alur Data Science</div>', unsafe_allow_html=True)
    st.markdown(
        """
        1. **Business Understanding:** Merumuskan masalah penentuan jenis komoditas awal dan menetapkan batasan prediksi.
        2. **Data Understanding:** Menginspeksi struktur file CSV lokal, tipe data, missing values, duplikasi, statistik deskriptif, sebaran kelas, dan korelasi fitur.
        3. **Data Preparation:** Memvalidasi fitur numerik dan target, mengaudit kualitas data tanpa penghapusan sewenang-wenang, membagi train-test secara terstratifikasi (`80:20`), dan mencegah *data leakage* melalui `Pipeline`.
        4. **Modeling:** Melatih dan membandingkan Decision Tree, Random Forest, dan K-Nearest Neighbors (`StandardScaler` pada pipeline KNN).
        5. **Evaluation:** Mengevaluasi seluruh kandidat menggunakan Stratified K-Fold CV pada data latih serta Accuracy, Macro Precision, Macro Recall, Macro F1-score, Confusion Matrix, dan Classification Report pada data uji.
        6. **Deployment:** Menyajikan model terbaik tersimpan pada antarmuka web Streamlit yang memvalidasi rentang input terhadap data latih.
        """
    )

    st.markdown('<div class="section-heading">Teknologi yang Digunakan</div>', unsafe_allow_html=True)
    tech_df = pd.DataFrame(
        [
            {"Komponen": "Bahasa Pemrograman", "Teknologi": "Python", "Versi Terpasang": platform.python_version()},
            {"Komponen": "Pengolahan Data", "Teknologi": "Pandas & NumPy", "Versi Terpasang": f"pandas {pd.__version__}, numpy {np.__version__}"},
            {"Komponen": "Machine Learning", "Teknologi": "Scikit-learn", "Versi Terpasang": sklearn.__version__},
            {"Komponen": "Serialisasi Model", "Teknologi": "Joblib", "Versi Terpasang": joblib.__version__},
            {"Komponen": "Visualisasi Interaktif", "Teknologi": "Plotly", "Versi Terpasang": plotly.__version__},
            {"Komponen": "Antarmuka Web", "Teknologi": "Streamlit", "Versi Terpasang": st.__version__},
        ]
    )
    st.dataframe(tech_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Informasi Dataset yang Tersedia</div>', unsafe_allow_html=True)
    if dataset_bundle is not None:
        summary = dataset_bundle["summary"]
        st.write(
            f"- **File dataset lokal:** `dataset/{summary['file_name']}` ({summary['n_rows']:,} baris, {summary['n_cols']} kolom, {summary['n_classes']} kelas target).\n"
            f"- **Fitur input:** {', '.join(summary['feature_cols'])}.\n"
            f"- **Kolom target:** `{summary['target_col']}`.\n"
            "- **Transparansi informasi sumber:** Direktori proyek hanya menyertakan file CSV lokal tanpa berkas dokumentasi sumber eksternal; karena itu tidak ada klaim institusi pembuat dataset, dan kolom `N`, `P`, `K` ditampilkan tanpa satuan karena satuan tidak dicantumkan di dalam file CSV."
        )
    else:
        st.write("Dataset lokal tidak ditemukan saat halaman ini dimuat.")

    if model_bundle is not None:
        _, eval_data = model_bundle
        audit = eval_data.get("data_quality_audit", {})
        if audit.get("notes"):
            st.caption(f"Catatan audit data: {audit['notes']}")

    st.markdown('<div class="section-heading">Batasan Penggunaan</div>', unsafe_allow_html=True)
    st.warning(
        "Sistem ini menghasilkan rekomendasi berdasarkan pola pada dataset lokal semata. "
        "Hasil prediksi bukan jaminan produktivitas atau keuntungan panen, tidak memperhitungkan "
        "faktor eksternal di luar fitur dataset (seperti hama, varietas benih, irigasi teknis, atau kondisi pasar), "
        "dan bukan pengganti konsultasi ahli pertanian."
    )


def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    st.set_page_config(
        page_title="Rekomendasi Komoditas Pertanian",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_styles()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = PAGES[0]

    dataset_bundle: dict[str, Any] | None = None
    dataset_error: str | None = None
    try:
        dataset_bundle = get_dataset_bundle()
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        dataset_error = str(exc)
    except Exception as exc:
        dataset_error = f"Terjadi kesalahan saat membaca dataset lokal: {exc}"

    model_bundle: tuple[Any, dict[str, Any]] | None = None
    model_error: str | None = None
    try:
        model_bundle = get_model_bundle()
    except ModelNotAvailableError as exc:
        model_error = str(exc)
    except Exception as exc:
        model_error = f"Terjadi kesalahan saat memuat model tersimpan: {exc}"

    with st.sidebar:
        st.markdown("## Rekomendasi Komoditas")
        st.caption("Klasifikasi Multiclass Berbasis Tanah & Lingkungan")
        st.radio(
            "Navigasi Halaman",
            options=PAGES,
            key="current_page",
            label_visibility="collapsed",
        )

        st.divider()
        ds_status = (
            f"Siap (<code>{dataset_bundle['summary']['file_name']}</code>, {dataset_bundle['summary']['n_rows']:,} baris)"
            if dataset_bundle is not None
            else "Belum tersedia"
        )
        mdl_status = (
            f"Siap (<code>{model_bundle[1]['best_model_name']}</code>)"
            if model_bundle is not None
            else "Belum dilatih"
        )
        st.markdown(
            f"""
            <div class="sidebar-status">
                <strong>Status Sistem</strong><br>
                Dataset: {ds_status}<br>
                Model: {mdl_status}
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_page = st.session_state["current_page"]
    if active_page == "Beranda":
        render_home_page(dataset_bundle, dataset_error, model_bundle, model_error)
    elif active_page == "Rekomendasi Komoditas":
        render_recommendation_page(model_bundle, model_error)
    elif active_page == "Eksplorasi Dataset":
        render_eda_page(dataset_bundle, dataset_error)
    elif active_page == "Evaluasi Model":
        render_evaluation_page(model_bundle, model_error)
    elif active_page == "Tentang Sistem":
        render_about_page(dataset_bundle, model_bundle)


if __name__ == "__main__":
    main()
