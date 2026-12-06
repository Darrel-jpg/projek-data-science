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
