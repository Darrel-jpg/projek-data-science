"""Aplikasi web satu halaman Sistem Rekomendasi Komoditas Pertanian berbasis Streamlit."""

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    FEATURE_METADATA,
    get_crop_display_name,
    get_feature_label,
)
from src.recommender import (
    ModelNotAvailableError,
    PredictionInputError,
    load_trained_artifacts,
    predict_commodity,
    validate_and_check_ranges,
)
from src.visualizations import plot_crop_profile_comparison


def inject_custom_styles() -> None:
    """Menerapkan desain dashboard Bento modern satu halaman yang ringkas dan bersih."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
                color: #0F172A;
            }

            /* Sembunyikan sidebar & chrome bawaan agar tampil sebagai web app satu halaman murni */
            [data-testid="stSidebar"],
            [data-testid="collapsedControl"],
            [data-testid="stAppDeployButton"],
            #MainMenu {
                display: none !important;
            }

            [data-testid="stHeader"] {
                background: transparent !important;
                height: 1.5rem !important;
            }

            .stApp {
                background-color: #F1F5F9;
            }

            .block-container {
                max-width: 1220px;
                padding: 1.1rem 2rem 2.5rem 2rem;
            }

            /* Kartu Bento utama */
            .st-key-input_card,
            .st-key-range_card,
            .st-key-candidates_card,
            .st-key-profile_card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 20px;
                padding: 1.4rem 1.5rem;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
            }

            .st-key-top_header_card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 18px;
                padding: 0.9rem 1.35rem;
                box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
                margin-bottom: 0.45rem;
            }

            /* Hapus margin-bottom negatif bawaan stMarkdownContainer di elemen terakhir kartu */
            .st-key-top_header_card [data-testid="stMarkdownContainer"],
            [data-testid="stElementContainer"]:last-child [data-testid="stMarkdownContainer"] {
                margin-bottom: 0 !important;
            }

            /* Header aplikasi */
            .app-header-wrap {
                display: flex;
                align-items: center;
                gap: 0.85rem;
            }
            .app-logo-box {
                width: 44px;
                height: 44px;
                border-radius: 12px;
                background-color: #ECFDF5;
                border: 1px solid #BBF7D0;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
                overflow: hidden;
            }
            .app-logo-box img {
                width: 30px;
                height: 30px;
                object-fit: contain;
                display: block;
            }
            .stMarkdown h1.app-title {
                margin: 0 !important;
                padding: 0 !important;
                font-size: 1.3rem !important;
                font-weight: 700 !important;
                color: #0F172A !important;
                line-height: 1.25 !important;
                letter-spacing: -0.015em !important;
            }
            .app-subtitle {
                margin: 0.12rem 0 0 0 !important;
                font-size: 0.85rem !important;
                color: #64748B !important;
                line-height: 1.35 !important;
            }

            /* Heading dalam kartu */
            .stMarkdown h2.card-title {
                margin: 0 !important;
                padding: 0 !important;
                font-size: 1.05rem !important;
                font-weight: 700 !important;
                color: #0F172A !important;
                line-height: 1.3 !important;
                letter-spacing: -0.01em !important;
            }
            .card-desc {
                margin: 0.2rem 0 0 0 !important;
                font-size: 0.83rem !important;
                color: #64748B !important;
                line-height: 1.4 !important;
            }
            .group-divider {
                margin: 0.8rem 0 0.45rem 0;
                padding-bottom: 0.3rem;
                border-bottom: 1px solid #F1F5F9;
                font-size: 0.83rem;
                font-weight: 600;
                color: #334155;
            }

            /* Styling input numerik dan tombol */
            div[data-testid="stNumberInput"] label p {
                font-size: 0.84rem !important;
                font-weight: 600 !important;
                color: #1E293B !important;
            }
            div[data-testid="stNumberInput"] [data-baseweb="input"] {
                border-radius: 11px !important;
                background-color: #F8FAFC !important;
                border: 1px solid #CBD5E1 !important;
                transition: border-color 150ms ease, background-color 150ms ease;
            }
            div[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
                background-color: #FFFFFF !important;
                border-color: #15803D !important;
                box-shadow: 0 0 0 3px rgba(21, 128, 61, 0.14) !important;
            }
            div[data-testid="stNumberInput"] input {
                font-family: 'JetBrains Mono', monospace !important;
                font-size: 0.92rem !important;
                font-weight: 500 !important;
                color: #0F172A !important;
            }

            .stButton > button {
                border-radius: 11px !important;
                font-weight: 600 !important;
                font-size: 0.88rem !important;
                padding: 0.55rem 1rem !important;
                transition: background-color 150ms ease, border-color 150ms ease;
            }
            .stButton > button[kind="primary"] {
                background-color: #15803D !important;
                border-color: #15803D !important;
                color: #FFFFFF !important;
            }
            .stButton > button[kind="primary"]:hover {
                background-color: #166534 !important;
                border-color: #166534 !important;
            }
            .stButton > button[kind="secondary"] {
                background-color: #F8FAFC !important;
                border: 1px solid #CBD5E1 !important;
                color: #334155 !important;
            }
            .stButton > button[kind="secondary"]:hover {
                background-color: #F1F5F9 !important;
                border-color: #94A3B8 !important;
            }

            div[data-testid="stPopover"] > button {
                border-radius: 999px !important;
                background-color: #F8FAFC !important;
                border: 1px solid #CBD5E1 !important;
                color: #1E293B !important;
                font-size: 0.81rem !important;
                font-weight: 600 !important;
                padding: 0.35rem 0.85rem !important;
            }
            div[data-testid="stPopover"] > button:hover {
                border-color: #15803D !important;
                color: #15803D !important;
            }

            /* Action bar status di bawah form */
            .action-strip {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 0.65rem 0.9rem;
                margin-top: 0.75rem;
                margin-bottom: 0.75rem;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.75rem;
            }
            .action-strip-text {
                font-size: 0.83rem;
                color: #334155;
                margin: 0;
            }
            .status-pill {
                display: inline-block;
                padding: 0.2rem 0.6rem;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 600;
                white-space: nowrap;
            }
            .pill-neutral {
                background-color: #E2E8F0;
                color: #475569;
            }
            .pill-ok {
                background-color: #DCFCE7;
                color: #166534;
            }
            .pill-warn {
                background-color: #FEF3C7;
                color: #B45309;
            }

            /* Tabel status parameter */
            .param-table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 0.5rem;
            }
            .param-table th {
                text-align: left;
                font-size: 0.77rem;
                font-weight: 600;
                color: #64748B;
                padding: 0.42rem 0.35rem;
                border-bottom: 1px solid #E2E8F0;
            }
            .param-table td {
                font-size: 0.83rem;
                color: #1E293B;
                padding: 0.5rem 0.35rem;
                border-bottom: 1px solid #F1F5F9;
                vertical-align: middle;
            }
            .param-table tr:last-child td {
                border-bottom: none;
            }
            .mono-val {
                font-family: 'JetBrains Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-weight: 600;
                color: #0F172A;
            }
            .mono-muted {
                font-family: 'JetBrains Mono', monospace;
                font-variant-numeric: tabular-nums;
                font-size: 0.78rem;
                color: #64748B;
            }

            /* Kartu Hero hasil kanan atas */
            .hero-status-card {
                background-color: #15803D;
                color: #FFFFFF;
                border-radius: 20px;
                padding: 1.35rem 1.5rem;
                box-shadow: 0 8px 24px rgba(21, 128, 61, 0.16);
                margin-bottom: 0.85rem;
            }
            .stMarkdown h2.hero-status-title {
                margin: 0 !important;
                padding: 0 !important;
                font-size: 1.35rem !important;
                font-weight: 800 !important;
                color: #FFFFFF !important;
                line-height: 1.22 !important;
                letter-spacing: -0.015em !important;
            }
            .hero-status-sub {
                margin: 0.35rem 0 0 0 !important;
                font-size: 0.86rem !important;
                color: #ECFDF5 !important;
                line-height: 1.45 !important;
            }
            .hero-result-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 20px;
                padding: 1.35rem 1.5rem;
                box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
                margin-bottom: 0.85rem;
            }
            .result-top-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                flex-wrap: wrap;
                margin-bottom: 0.4rem;
            }
            .result-kicker {
                font-size: 0.83rem;
                font-weight: 600;
                color: #15803D;
            }
            .stMarkdown h2.result-crop-main {
                margin: 0 !important;
                padding: 0 !important;
                font-size: 1.95rem !important;
                font-weight: 800 !important;
                color: #0F172A !important;
                line-height: 1.15 !important;
                letter-spacing: -0.02em !important;
            }
            .result-crop-sub {
                margin: 0.18rem 0 0.6rem 0;
                font-size: 0.96rem;
                font-weight: 600;
                color: #475569;
            }
            .result-note {
                margin: 0;
                font-size: 0.8rem;
                color: #64748B;
                padding-top: 0.55rem;
                border-top: 1px solid #F1F5F9;
            }

            /* Progress bar kandidat teratas */
            .cand-row {
                margin-top: 0.7rem;
            }
            .cand-meta {
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                margin-bottom: 0.28rem;
                gap: 0.5rem;
            }
            .cand-name {
                font-size: 0.86rem;
                font-weight: 600;
                color: #0F172A;
            }
            .cand-score {
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.83rem;
                font-weight: 600;
                color: #15803D;
            }
            .cand-track {
                width: 100%;
                height: 8px;
                background-color: #EEF2F7;
                border-radius: 999px;
                overflow: hidden;
            }
            .cand-fill-primary {
                height: 100%;
                background-color: #15803D;
                border-radius: 999px;
            }
            .cand-fill-secondary {
                height: 100%;
                background-color: #86EFAC;
                border-radius: 999px;
            }

            .subtle-footnote {
                margin-top: 0.65rem;
                font-size: 0.79rem;
                color: #64748B;
                line-height: 1.45;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Memuat pipeline model terlatih dan metadata evaluasi dari disk."""
    return load_trained_artifacts()


def _reset_recommendation_form(feature_cols: list[str]) -> None:
    """Mengosongkan seluruh kolom input dan membersihkan hasil prediksi sebelumnya."""
    for col in feature_cols:
        st.session_state[f"input_{col}"] = None
    st.session_state["prediction_output"] = None
    st.session_state["prediction_warnings"] = []
    st.session_state["prediction_errors"] = []


def _apply_sample_example(example_values: dict[str, float], feature_cols: list[str]) -> None:
    """Mengisi formulir dengan satu contoh baris nyata dari data latih."""
    for col in feature_cols:
        st.session_state[f"input_{col}"] = float(example_values[col])
    st.session_state["prediction_output"] = None
    st.session_state["prediction_warnings"] = []
    st.session_state["prediction_errors"] = []


def _render_header_bar() -> None:
    """Menampilkan header aplikasi satu halaman secara ringkas."""
    with st.container(key="top_header_card", border=False):
        st.markdown(
            """
            <div class="app-header-wrap">
                <div class="app-logo-box" aria-hidden="true">
                    <img width="48" height="48" src="https://img.icons8.com/fluency/48/plant-under-sun.png" alt="plant-under-sun"/>
                </div>
                <div>
                    <h1 class="app-title">Rekomendasi Komoditas Pertanian</h1>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_parameter_status_table(
    feature_cols: list[str],
    train_ranges: dict[str, dict[str, float]],
) -> None:
    """Menampilkan daftar ringkas nilai input terhadap rentang data latih."""
    rows_html: list[str] = []
    for col in feature_cols:
        label = html.escape(get_feature_label(col))
        ref = train_ranges.get(col, {})
        min_v = ref.get("min")
        max_v = ref.get("max")
        range_str = f"{min_v:.2f} – {max_v:.2f}" if min_v is not None and max_v is not None else "—"

        val = st.session_state.get(f"input_{col}")
        if val is None:
            val_str = "—"
            pill_html = '<span class="status-pill pill-neutral">Kosong</span>'
        else:
            num_val = float(val)
            val_str = f"{num_val:.2f}"
            meta = FEATURE_METADATA.get(col)
            out_phys = False
            if meta is not None:
                if meta["min_physical"] is not None and num_val < meta["min_physical"]:
                    out_phys = True
                if meta["max_physical"] is not None and num_val > meta["max_physical"]:
                    out_phys = True

            out_train = (min_v is not None and num_val < min_v) or (
                max_v is not None and num_val > max_v
            )
            if out_train or out_phys:
                pill_html = '<span class="status-pill pill-warn">Ekstrapolasi</span>'
            else:
                pill_html = '<span class="status-pill pill-ok">Sesuai</span>'

        rows_html.append(
            f"<tr>"
            f"<td>{label}</td>"
            f'<td class="mono-val">{val_str}</td>'
            f'<td class="mono-muted">{range_str}</td>'
            f'<td style="text-align:right;">{pill_html}</td>'
            f"</tr>"
        )

    table_html = (
        '<table class="param-table">'
        "<thead><tr>"
        "<th>Parameter</th>"
        "<th>Input</th>"
        "<th>Rentang Latih</th>"
        '<th style="text-align:right;">Status</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_input_column(eval_data: dict[str, Any], model: Any) -> None:
    """Kolom kiri Bento: formulir parameter input dan ringkasan rentang data latih."""
    feature_cols: list[str] = eval_data["feature_cols"]
    train_ranges: dict[str, dict[str, float]] = eval_data["train_feature_ranges"]
    sample_examples: list[dict[str, Any]] = eval_data.get("sample_examples", [])

    with st.container(key="input_card", border=False):
        head_l, head_r = st.columns([2.2, 1.0], vertical_alignment="center")
        with head_l:
            st.markdown(
                '<h2 class="card-title">Parameter Tanah & Lingkungan</h2>',
                unsafe_allow_html=True,
            )
        with head_r:
            if sample_examples:
                with st.popover("Contoh Uji Coba", use_container_width=True):
                    st.caption("Contoh sampel dataset (bukan rekomendasi nyata).")
                    for idx, ex in enumerate(sample_examples):
                        st.button(
                            f"Sampel: {get_crop_display_name(ex['label'])}",
                            key=f"sample_btn_{idx}",
                            use_container_width=True,
                            on_click=_apply_sample_example,
                            args=(ex["values"], feature_cols),
                        )

        soil_cols = [c for c in ["N", "P", "K"] if c in feature_cols]
        env_cols = [c for c in feature_cols if c not in soil_cols]

        if soil_cols:
            st.markdown('<div class="group-divider">Unsur Hara Tanah</div>', unsafe_allow_html=True)
            soil_grid = st.columns(len(soil_cols), gap="small")
            for idx, col in enumerate(soil_cols):
                meta = FEATURE_METADATA.get(col)
                ref = train_ranges.get(col, {})
                min_ref, max_ref = ref.get("min"), ref.get("max")
                range_hint = (
                    f"{min_ref:.0f} – {max_ref:.0f}"
                    if min_ref is not None and max_ref is not None
                    else "Angka"
                )
                with soil_grid[idx]:
                    st.number_input(
                        label=get_feature_label(col),
                        key=f"input_{col}",
                        step=float(meta["step"]) if meta else 1.0,
                        format="%.2f",
                        placeholder=range_hint,
                        help=f"Rentang data latih: {range_hint}.",
                    )

        if env_cols:
            st.markdown(
                '<div class="group-divider">Kondisi Lingkungan & pH</div>',
                unsafe_allow_html=True,
            )
            env_grid = st.columns(2, gap="small")
            for idx, col in enumerate(env_cols):
                meta = FEATURE_METADATA.get(col)
                ref = train_ranges.get(col, {})
                min_ref, max_ref = ref.get("min"), ref.get("max")
                range_hint = (
                    f"{min_ref:.2f} – {max_ref:.2f}"
                    if min_ref is not None and max_ref is not None
                    else "Angka"
                )
                with env_grid[idx % 2]:
                    st.number_input(
                        label=get_feature_label(col),
                        key=f"input_{col}",
                        step=float(meta["step"]) if meta else 0.1,
                        format="%.2f",
                        placeholder=range_hint,
                        help=f"Rentang data latih: {range_hint}.",
                    )

        current_inputs = {col: st.session_state.get(f"input_{col}") for col in feature_cols}
        filled_count = sum(1 for v in current_inputs.values() if v is not None)
        _, live_warnings = validate_and_check_ranges(current_inputs, feature_cols, train_ranges)

        if filled_count < len(feature_cols):
            strip_text = f"{filled_count}/{len(feature_cols)} parameter terisi"
            strip_pill = '<span class="status-pill pill-neutral">Belum lengkap</span>'
        elif live_warnings:
            strip_text = f"{filled_count}/{len(feature_cols)} terisi · {len(live_warnings)} di luar rentang"
            strip_pill = '<span class="status-pill pill-warn">Ekstrapolasi</span>'
        else:
            strip_text = f"{filled_count}/{len(feature_cols)} parameter terisi"
            strip_pill = '<span class="status-pill pill-ok">Siap</span>'

        st.markdown(
            f"""
            <div class="action-strip">
                <p class="action-strip-text">{html.escape(strip_text)}</p>
                {strip_pill}
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_pred_col, btn_reset_col = st.columns([1.45, 1.0], gap="small")
        with btn_pred_col:
            predict_clicked = st.button(
                "Prediksi Komoditas",
                type="primary",
                use_container_width=True,
            )
        with btn_reset_col:
            st.button(
                "Reset Formulir",
                type="secondary",
                use_container_width=True,
                on_click=_reset_recommendation_form,
                args=(feature_cols,),
            )

        if predict_clicked:
            errors, warnings = validate_and_check_ranges(
                current_inputs, feature_cols, train_ranges
            )
            st.session_state["prediction_errors"] = errors
            st.session_state["prediction_warnings"] = warnings

            if errors:
                st.session_state["prediction_output"] = None
            else:
                try:
                    clean_inputs = {col: float(current_inputs[col]) for col in feature_cols}
                    st.session_state["prediction_output"] = predict_commodity(
                        model, clean_inputs, feature_cols, top_k=3
                    )
                except PredictionInputError as exc:
                    st.session_state["prediction_errors"] = [str(exc)]
                    st.session_state["prediction_output"] = None
                except Exception as exc:
                    st.session_state["prediction_errors"] = [
                        f"Gagal menjalankan prediksi: {exc}"
                    ]
                    st.session_state["prediction_output"] = None

        if st.session_state["prediction_errors"]:
            for err in st.session_state["prediction_errors"]:
                st.error(err)

        if st.session_state["prediction_warnings"]:
            for warn in st.session_state["prediction_warnings"]:
                st.warning(warn)

    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)

    with st.container(key="range_card", border=False):
        st.markdown(
            '<h2 class="card-title">Status Input vs Rentang Data Latih</h2>',
            unsafe_allow_html=True,
        )
        _render_parameter_status_table(feature_cols, train_ranges)


def _render_result_column(eval_data: dict[str, Any]) -> None:
    """Kolom kanan Bento: hasil rekomendasi utama, kandidat teratas, dan grafik profil."""
    feature_cols: list[str] = eval_data["feature_cols"]
    train_ranges: dict[str, dict[str, float]] = eval_data["train_feature_ranges"]
    crop_profiles: dict[str, dict[str, dict[str, float]]] = eval_data.get(
        "crop_feature_profiles", {}
    )
    output = st.session_state.get("prediction_output")
    warnings = st.session_state.get("prediction_warnings", [])

    if output is None:
        st.markdown(
            """
            <div class="hero-status-card">
                <h2 class="hero-status-title">Menunggu Input Lahan</h2>
                <p class="hero-status-sub">
                    Isi 7 parameter di sebelah kiri lalu klik <strong>Prediksi Komoditas</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(key="profile_card", border=False):
            st.markdown(
                """
                <h2 class="card-title">Referensi Nilai Data Latih</h2>
                <p class="card-desc">Nilai kuartil (Q25–Q75) dan median pada dataset latih.</p>
                """,
                unsafe_allow_html=True,
            )
            ref_rows = []
            for col in feature_cols:
                r = train_ranges[col]
                ref_rows.append(
                    {
                        "Parameter": get_feature_label(col),
                        "Q25": round(r["q25"], 2),
                        "Median": round(r["median"], 2),
                        "Q75": round(r["q75"], 2),
                    }
                )
            st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)
            st.markdown(
                '<p class="subtle-footnote">Hasil prediksi mengacu pada pola dataset dan bukan jaminan hasil panen.</p>',
                unsafe_allow_html=True,
            )
        return

    predicted_crop = output["predicted_crop"]
    display_crop = get_crop_display_name(predicted_crop)
    raw_only = predicted_crop
    indo_only = display_crop.replace(f"{raw_only} ", "").strip("()") if "(" in display_crop else ""

    range_badge = (
        '<span class="status-pill pill-warn">Ekstrapolasi</span>'
        if warnings
        else '<span class="status-pill pill-ok">Sesuai Rentang</span>'
    )
    sub_html = f'<div class="result-crop-sub">{html.escape(indo_only)}</div>' if indo_only else ""

    st.markdown(
        f"""
        <div class="hero-result-card">
            <div class="result-top-row">
                <span class="result-kicker">Rekomendasi Komoditas Utama</span>
                {range_badge}
            </div>
            <h2 class="result-crop-main">{html.escape(raw_only)}</h2>
            {sub_html}
            <p class="result-note">Berdasarkan pola dataset; bukan jaminan hasil panen.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="candidates_card", border=False):
        if output["supports_proba"] and output["top_candidates"]:
            st.markdown(
                """
                <h2 class="card-title">Kandidat Teratas</h2>
                <p class="card-desc">Skor probabilitas prediksi model.</p>
                """,
                unsafe_allow_html=True,
            )
            cand_blocks: list[str] = []
            for idx, cand in enumerate(output["top_candidates"]):
                pct = cand["score"] * 100.0
                fill_cls = "cand-fill-primary" if idx == 0 else "cand-fill-secondary"
                bar_width = 0.0 if pct <= 0.0 else max(pct, 1.5)
                cand_label = html.escape(get_crop_display_name(cand["crop"]))
                cand_blocks.append(
                    f"""
                    <div class="cand-row">
                        <div class="cand-meta">
                            <span class="cand-name">#{idx + 1} · {cand_label}</span>
                            <span class="cand-score">{pct:.1f}%</span>
                        </div>
                        <div class="cand-track">
                            <div class="{fill_cls}" style="width: {bar_width:.2f}%;"></div>
                        </div>
                    </div>
                    """
                )
            st.markdown("".join(cand_blocks), unsafe_allow_html=True)
        else:
            st.markdown(
                """
                <h2 class="card-title">Kandidat Prediksi</h2>
                <p class="card-desc">Model aktif hanya menyediakan kelas prediksi utama.</p>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)

    with st.container(key="profile_card", border=False):
        crop_prof = crop_profiles.get(predicted_crop)
        if crop_prof:
            in_iqr_count = sum(
                1
                for col in feature_cols
                if crop_prof[col]["q25"] <= output["input_used"][col] <= crop_prof[col]["q75"]
            )
            st.markdown(
                f"""
                <h2 class="card-title">Kesesuaian Profil Input</h2>
                <p class="card-desc">
                    <strong>{in_iqr_count}/{len(feature_cols)}</strong> parameter berada pada kuartil khas (Q25–Q75) <code>{html.escape(predicted_crop)}</code>.
                </p>
                """,
                unsafe_allow_html=True,
            )
            fig = plot_crop_profile_comparison(
                user_inputs=output["input_used"],
                crop_profile=crop_prof,
                train_ranges=train_ranges,
                feature_cols=feature_cols,
                crop_label=predicted_crop,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown(
            '<p class="subtle-footnote">Bukan pengganti uji laboratorium tanah atau konsultasi ahli pertanian.</p>',
            unsafe_allow_html=True,
        )


def main() -> None:
    """Titik masuk aplikasi satu halaman Rekomendasi Komoditas Pertanian."""
    st.set_page_config(
        page_title="Rekomendasi Komoditas Pertanian",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_styles()

    model: Any = None
    eval_data: dict[str, Any] | None = None
    model_error: str | None = None
    try:
        model, eval_data = get_model_bundle()
    except ModelNotAvailableError as exc:
        model_error = str(exc)
    except Exception as exc:
        model_error = f"Terjadi kesalahan saat memuat model tersimpan: {exc}"

    _render_header_bar()

    if model_error or eval_data is None or model is None:
        st.error(
            model_error
            or "Model terlatih belum tersedia. Jalankan `python -m src.train_model` terlebih dahulu."
        )
        return

    feature_cols: list[str] = eval_data["feature_cols"]
    for col in feature_cols:
        if f"input_{col}" not in st.session_state:
            st.session_state[f"input_{col}"] = None
    if "prediction_output" not in st.session_state:
        st.session_state["prediction_output"] = None
    if "prediction_warnings" not in st.session_state:
        st.session_state["prediction_warnings"] = []
    if "prediction_errors" not in st.session_state:
        st.session_state["prediction_errors"] = []

    left_col, right_col = st.columns([1.14, 1.0], gap="medium")
    with left_col:
        _render_input_column(eval_data, model)
    with right_col:
        _render_result_column(eval_data)


if __name__ == "__main__":
    main()
