"""Modul visualisasi interaktif berbasis Plotly untuk EDA dan evaluasi model."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import get_feature_label

PRIMARY_GREEN = "#2E7D32"
DARK_GREEN = "#1B5E20"
MID_GREEN = "#43A047"
SOFT_SAGE = "#81C784"
SLATE_ACCENT = "#37474F"
GRID_COLOR = "#E2ECE5"
TEXT_COLOR = "#1B2A22"


def _apply_base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Menerapkan tata letak dan tipografi konsisten bernuansa hijau agrikultur."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT_COLOR)),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color=TEXT_COLOR, size=12),
        margin=dict(l=40, r=24, t=56, b=40),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color=TEXT_COLOR),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def plot_target_distribution(target_counts_df: pd.DataFrame) -> go.Figure:
    """Membuat grafik batang distribusi jumlah data untuk setiap kelas komoditas."""
    df_sorted = target_counts_df.sort_values("Jumlah Data", ascending=True)
    fig = px.bar(
        df_sorted,
        x="Jumlah Data",
        y="Komoditas",
        orientation="h",
        text="Jumlah Data",
        color_discrete_sequence=[PRIMARY_GREEN],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Jumlah sampel: %{x}<extra></extra>",
    )
    _apply_base_layout(fig, "Distribusi Jumlah Data per Kelas Komoditas", height=580)
    fig.update_layout(xaxis_title="Jumlah Sampel", yaxis_title="Komoditas (Label Aktual)")
    return fig


def plot_feature_distribution(df: pd.DataFrame, feature_col: str) -> go.Figure:
    """Membuat histogram dan box plot marginal untuk satu fitur numerik."""
    label = get_feature_label(feature_col)
    fig = px.histogram(
        df,
        x=feature_col,
        nbins=30,
        marginal="box",
        color_discrete_sequence=[MID_GREEN],
    )
    fig.update_traces(marker_line_color=DARK_GREEN, marker_line_width=0.6, selector=dict(type="histogram"))
    _apply_base_layout(fig, f"Distribusi Nilai Fitur: {label}", height=400)
    fig.update_layout(xaxis_title=label, yaxis_title="Frekuensi")
    return fig


def plot_feature_by_crop_boxplot(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
) -> go.Figure:
    """Membuat box plot sebaran fitur numerik per komoditas yang diurutkan berdasarkan median."""
    label = get_feature_label(feature_col)
    order = (
        df.groupby(target_col)[feature_col]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = px.box(
        df,
        x=target_col,
        y=feature_col,
        category_orders={target_col: order},
        color_discrete_sequence=[PRIMARY_GREEN],
    )
    _apply_base_layout(fig, f"Sebaran {label} per Komoditas (Diurutkan berdasarkan Median)", height=450)
    fig.update_layout(xaxis_title="Komoditas", yaxis_title=label)
    fig.update_xaxes(tickangle=-40)
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Membuat heatmap korelasi Pearson antar fitur numerik."""
    readable_labels = [get_feature_label(col) for col in corr_df.columns]
    z_vals = corr_df.values
    text_vals = [[f"{val:.2f}" for val in row] for row in z_vals]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=readable_labels,
            y=readable_labels,
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#C62828"],
                [0.5, "#F7FAF8"],
                [1.0, DARK_GREEN],
            ],
            text=text_vals,
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}<br>Korelasi: %{z:.3f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, "Matriks Korelasi Fitur Numerik (Pearson)", height=480)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-25)
    return fig


def plot_model_comparison(model_results: list[dict]) -> go.Figure:
    """Membuat grafik batang perbandingan Accuracy dan Macro F1-score antar model."""
    rows = []
    for item in model_results:
        rows.append(
            {
                "Model": item["model_name"],
                "Metrik": "Accuracy (Test Set)",
                "Skor": item["test_accuracy"],
            }
        )
        rows.append(
            {
                "Model": item["model_name"],
                "Metrik": "Macro F1-score (Test Set)",
                "Skor": item["test_f1_macro"],
            }
        )
        if item.get("cv_f1_macro_mean") is not None:
            rows.append(
                {
                    "Model": item["model_name"],
                    "Metrik": "Macro F1-score (CV Data Latih)",
                    "Skor": item["cv_f1_macro_mean"],
                }
            )

    comp_df = pd.DataFrame(rows)
    fig = px.bar(
        comp_df,
        x="Model",
        y="Skor",
        color="Metrik",
        barmode="group",
        text=comp_df["Skor"].map(lambda v: f"{v:.4f}"),
        color_discrete_map={
            "Accuracy (Test Set)": SLATE_ACCENT,
            "Macro F1-score (Test Set)": DARK_GREEN,
            "Macro F1-score (CV Data Latih)": SOFT_SAGE,
        },
    )
    fig.update_traces(textposition="outside")
    min_score = max(0.0, float(comp_df["Skor"].min()) - 0.08)
    _apply_base_layout(fig, "Perbandingan Performa Model Klasifikasi", height=430)
    fig.update_layout(
        yaxis=dict(range=[min_score, min(1.03, float(comp_df["Skor"].max()) + 0.03)], title="Skor"),
        xaxis_title="Model",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_labels: list[str],
    model_name: str,
) -> go.Figure:
    """Membuat heatmap confusion matrix dengan urutan label konsisten dan terbaca."""
    cm_array = np.asarray(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_array,
            x=class_labels,
            y=class_labels,
            colorscale=[
                [0.0, "#F5F9F6"],
                [0.2, "#C8E6C9"],
                [0.6, "#43A047"],
                [1.0, "#1B5E20"],
            ],
            text=cm_array,
            texttemplate="%{text}",
            hovertemplate="Aktual: <b>%{y}</b><br>Prediksi: <b>%{x}</b><br>Jumlah: %{z}<extra></extra>",
        )
    )
    _apply_base_layout(fig, f"Confusion Matrix — {model_name} (Test Set)", height=700)
    fig.update_layout(
        xaxis_title="Kelas Prediksi",
        yaxis_title="Kelas Aktual",
        margin=dict(l=90, r=24, t=60, b=90),
    )
    fig.update_xaxes(tickmode="array", tickvals=class_labels, ticktext=class_labels, tickangle=-45)
    fig.update_yaxes(tickmode="array", tickvals=class_labels, ticktext=class_labels, autorange="reversed")
    return fig


def plot_feature_importance(records: list[dict], method_label: str) -> go.Figure:
    """Membuat grafik batang horizontal untuk kontribusi relatif fitur pada model terbaik."""
    df_fi = pd.DataFrame(records).copy()
    df_fi["Label Fitur"] = df_fi["feature"].map(get_feature_label)
    df_fi = df_fi.sort_values("importance", ascending=True)

    fig = px.bar(
        df_fi,
        x="importance",
        y="Label Fitur",
        orientation="h",
        text=df_fi["importance"].map(lambda v: f"{v:.4f}"),
        color_discrete_sequence=[PRIMARY_GREEN],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Kontribusi relatif: %{x:.4f}<extra></extra>",
    )
    _apply_base_layout(fig, method_label, height=380)
    max_val = float(df_fi["importance"].max()) if not df_fi.empty else 1.0
    fig.update_layout(
        xaxis=dict(range=[0, max_val * 1.18], title="Skor Kontribusi Relatif"),
        yaxis_title="Fitur",
    )
    return fig


def plot_top_probabilities(candidates: list[dict]) -> go.Figure:
    """Membuat grafik batang skor/probabilitas prediksi model untuk kandidat teratas."""
    df_cand = pd.DataFrame(candidates).copy()
    df_cand = df_cand.sort_values("score", ascending=True)
    df_cand["persen"] = df_cand["score"] * 100.0

    fig = px.bar(
        df_cand,
        x="persen",
        y="crop",
        orientation="h",
        text=df_cand["persen"].map(lambda v: f"{v:.1f}%"),
        color_discrete_sequence=[MID_GREEN],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="Komoditas: <b>%{y}</b><br>Skor probabilitas model: %{x:.2f}%<extra></extra>",
    )
    _apply_base_layout(fig, "Kandidat Teratas Berdasarkan Skor Probabilitas Model", height=250)
    fig.update_layout(
        xaxis=dict(range=[0, 112], title="Skor / Probabilitas Prediksi Model (%)"),
        yaxis_title="Komoditas",
        margin=dict(l=40, r=24, t=46, b=32),
    )
    return fig


def plot_crop_profile_comparison(
    user_inputs: dict[str, float],
    crop_profile: dict[str, dict[str, float]],
    train_ranges: dict[str, dict[str, float]],
    feature_cols: list[str],
    crop_label: str,
) -> go.Figure:
    """Membandingkan input pengguna terhadap rentang kuartil (Q25-Q75) kelas komoditas pada data latih."""
    ordered_cols = list(reversed(feature_cols))
    labels = [get_feature_label(col) for col in ordered_cols]

    fig = go.Figure()

    for idx, col in enumerate(ordered_cols):
        global_min = float(train_ranges[col]["min"])
        global_max = float(train_ranges[col]["max"])
        span = global_max - global_min if global_max > global_min else 1.0

        def norm(val: float) -> float:
            return ((val - global_min) / span) * 100.0

        prof = crop_profile[col]
        q25_n = norm(float(prof["q25"]))
        q75_n = norm(float(prof["q75"]))
        med_n = norm(float(prof["median"]))
        raw_user = float(user_inputs[col])
        user_n = max(-6.0, min(106.0, norm(raw_user)))
        in_iqr = float(prof["q25"]) <= raw_user <= float(prof["q75"])

        # Latar rentang penuh data latih (0-100%)
        fig.add_trace(
            go.Scatter(
                x=[0.0, 100.0],
                y=[labels[idx], labels[idx]],
                mode="lines",
                line=dict(color="#E2E8F0", width=6),
                hoverinfo="skip",
                showlegend=(idx == 0),
                name="Rentang Data Latih",
            )
        )
        # Rentang kuartil khas komoditas (Q25-Q75)
        fig.add_trace(
            go.Scatter(
                x=[q25_n, q75_n],
                y=[labels[idx], labels[idx]],
                mode="lines",
                line=dict(color="#86EFAC", width=11),
                hovertemplate=(
                    f"<b>{labels[idx]}</b><br>"
                    f"Rentang khas {crop_label} (Q25–Q75): {prof['q25']:.2f} – {prof['q75']:.2f}<br>"
                    f"Median {crop_label}: {prof['median']:.2f}<extra></extra>"
                ),
                showlegend=(idx == 0),
                name=f"Rentang Khas {crop_label} (Q25–Q75)",
            )
        )
        # Median komoditas
        fig.add_trace(
            go.Scatter(
                x=[med_n],
                y=[labels[idx]],
                mode="markers",
                marker=dict(
                    symbol="line-ns-open",
                    size=13,
                    color="#15803D",
                    line=dict(width=2.5, color="#15803D"),
                ),
                hovertemplate=(
                    f"<b>{labels[idx]}</b><br>"
                    f"Median {crop_label}: {prof['median']:.2f}<extra></extra>"
                ),
                showlegend=(idx == 0),
                name=f"Median {crop_label}",
            )
        )
        # Nilai input pengguna
        fig.add_trace(
            go.Scatter(
                x=[user_n],
                y=[labels[idx]],
                mode="markers",
                marker=dict(
                    size=10,
                    color="#0F172A",
                    line=dict(width=2, color="#FFFFFF"),
                ),
                hovertemplate=(
                    f"<b>{labels[idx]}</b><br>"
                    f"Input Anda: <b>{raw_user:.2f}</b><br>"
                    f"Status Q25–Q75 {crop_label}: {'Di dalam rentang khas' if in_iqr else 'Di luar rentang khas'} "
                    f"({prof['q25']:.2f} – {prof['q75']:.2f})<extra></extra>"
                ),
                showlegend=(idx == 0),
                name="Input Anda",
            )
        )

    fig.update_layout(
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#1E293B", size=12),
        margin=dict(l=10, r=16, t=34, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#0F172A"),
        xaxis=dict(
            range=[-8, 108],
            tickvals=[0, 25, 50, 75, 100],
            ticktext=["Min", "25%", "50%", "75%", "Max"],
            gridcolor="#F1F5F9",
            zeroline=False,
            title="Posisi Relatif terhadap Rentang Data Latih",
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig
