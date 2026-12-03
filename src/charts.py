"""Modul visualisasi Plotly terstandar tema terang, bebas overlap, dan siap baca."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import CATEGORIES, CATEGORY_COLORS, CATEGORY_SHORT_LABELS
from src.features_color import COLOR_SPACES

# Warna kategori yang tetap kontras di atas latar putih (#FFFFFF)
PLOT_CATEGORY_COLORS = {
    "undercooked": "#D99B00",
    "cooked": "#C67C2E",
    "overcooked": "#5C2A14",
}

PLOT_GROUP_COLORS = {
    "RGB": "#B91C1C",
    "HSV": "#D97706",
    "CIE Lab": "#7C3F18",
    "GLCM": "#1D4ED8",
    "Lainnya": "#52525B",
}

FEATURE_DISPLAY_NAMES = {
    "HSV_V_std": "Variasi Kecerahan (HSV V Std)",
    "HSV_V_mean": "Rata-rata Kecerahan (HSV V Mean)",
    "HSV_S_mean": "Kepekatan Warna (HSV S Mean)",
    "HSV_H_mean": "Nada Warna (HSV H Mean)",
    "RGB_R_std": "Variasi Kanal Merah (RGB R Std)",
    "RGB_G_std": "Variasi Kanal Hijau (RGB G Std)",
    "RGB_B_std": "Variasi Kanal Biru (RGB B Std)",
    "RGB_R_mean": "Rata-rata Merah (RGB R Mean)",
    "RGB_G_mean": "Rata-rata Hijau (RGB G Mean)",
    "RGB_B_mean": "Rata-rata Biru (RGB B Mean)",
    "Lab_L_mean": "Rata-rata Kecerahan (Lab L* Mean)",
    "Lab_L_std": "Variasi Kecerahan (Lab L* Std)",
    "Lab_a_mean": "Rata-rata Merah-Hijau (Lab a* Mean)",
    "Lab_a_std": "Variasi Merah-Hijau (Lab a* Std)",
    "Lab_b_mean": "Rata-rata Biru-Kuning (Lab b* Mean)",
    "Lab_b_std": "Variasi Biru-Kuning (Lab b* Std)",
    "GLCM_contrast": "Kontras Tekstur (GLCM Contrast)",
    "GLCM_homogeneity": "Kehalusan Tekstur (GLCM Homogeneity)",
    "GLCM_energy": "Keteraturan Tekstur (GLCM Energy)",
    "GLCM_correlation": "Korelasi Tekstur (GLCM Correlation)",
    "GLCM_entropy": "Kompleksitas Tekstur (GLCM Entropy)",
}


def format_feature_label(col_name: str) -> str:
    """Mengubah nama kolom teknis menjadi label yang lebih mudah dipahami."""
    if col_name in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[col_name]
    parts = col_name.split("_")
    if len(parts) == 3:
        sp, ch, mom = parts
        mom_map = {"mean": "Mean", "std": "Std", "skew": "Skew", "kurt": "Kurt"}
        return f"{sp} {ch} ({mom_map.get(mom, mom)})"
    return col_name


def _apply_light_layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color="#18181B"),
            x=0.0,
            xref="container",
            xanchor="left",
            y=0.97,
            yref="container",
            yanchor="top",
            pad=dict(l=16, t=4),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#18181B", size=12),
        height=height,
    )
    return fig


def build_color_histograms(artifacts: list, space_choice: str) -> go.Figure:
    """Membangun 1 grafik 3-panel horizontal dengan 1 legend tunggal di atas."""
    ch_names = COLOR_SPACES[space_choice]["channels"]
    axis_labels = {
        "Lab": ("Nilai L* (0-100)", "Nilai a* (Hijau-Merah)", "Nilai b* (Biru-Kuning)"),
        "HSV": ("Nilai Hue (0-180)", "Nilai Saturation (0-255)", "Nilai Value (0-255)"),
        "RGB": ("Intensitas Red (0-255)", "Intensitas Green (0-255)", "Intensitas Blue (0-255)"),
    }[space_choice]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"Kanal {ch}" for ch in ch_names],
        horizontal_spacing=0.07,
    )

    for ch_idx, ch_name in enumerate(ch_names):
        for cat in CATEGORIES:
            cat_arts = [a for a in artifacts if a.sample.category == cat]
            if not cat_arts:
                continue
            centers = cat_arts[0].histograms[space_choice][ch_name]["centers"]
            avg_counts = np.mean([a.histograms[space_choice][ch_name]["counts"] for a in cat_arts], axis=0)
            fig.add_trace(
                go.Scatter(
                    x=centers,
                    y=avg_counts,
                    mode="lines",
                    name=CATEGORY_SHORT_LABELS[cat],
                    legendgroup=cat,
                    showlegend=(ch_idx == 0),
                    line=dict(color=PLOT_CATEGORY_COLORS[cat], width=2.4),
                    fill="tozeroy",
                ),
                row=1,
                col=ch_idx + 1,
            )

        fig.update_xaxes(
            title_text=axis_labels[ch_idx],
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#D4D4D8",
            row=1,
            col=ch_idx + 1,
        )
        fig.update_yaxes(
            title_text="Proporsi Piksel ROI" if ch_idx == 0 else "",
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#D4D4D8",
            row=1,
            col=ch_idx + 1,
        )

    _apply_light_layout(fig, f"Distribusi Piksel ROI pada Ruang Warna {space_choice}", height=390)
    fig.update_layout(
        margin=dict(l=55, r=20, t=122, b=55),
        legend=dict(
            orientation="h",
            y=1.14,
            yanchor="bottom",
            x=0.5,
            xanchor="center",
            bgcolor="rgba(255,255,255,0.95)",
        ),
    )
    return fig


def build_color_boxplot(features_df: pd.DataFrame, space_choice: str = "Lab") -> go.Figure:
    """Boxplot rata-rata kanal warna untuk ruang warna Lab, HSV, atau RGB."""
    space_cfg = {
        "Lab": {
            "channels": [
                ("Lab_L_mean", "Kecerahan (L*)"),
                ("Lab_a_mean", "Merah-Hijau (a*)"),
                ("Lab_b_mean", "Biru-Kuning (b*)"),
            ],
            "title": "Sebaran Rata-Rata CIE L*a*b* Antar Kondisi Kematangan",
            "xaxis": "Komponen Warna CIE Lab",
        },
        "HSV": {
            "channels": [
                ("HSV_H_mean", "Nada Warna (H)"),
                ("HSV_S_mean", "Kepekatan (S)"),
                ("HSV_V_mean", "Kecerahan (V)"),
            ],
            "title": "Sebaran Rata-Rata HSV Antar Kondisi Kematangan",
            "xaxis": "Komponen Warna HSV",
        },
        "RGB": {
            "channels": [
                ("RGB_R_mean", "Kanal Merah (R)"),
                ("RGB_G_mean", "Kanal Hijau (G)"),
                ("RGB_B_mean", "Kanal Biru (B)"),
            ],
            "title": "Sebaran Rata-Rata RGB Antar Kondisi Kematangan",
            "xaxis": "Komponen Warna RGB",
        },
    }
    cfg = space_cfg.get(space_choice, space_cfg["Lab"])
    channel_map = cfg["channels"]

    fig = go.Figure()
    for cat in CATEGORIES:
        sub = features_df[features_df["category"] == cat]
        if sub.empty:
            continue
        x_vals: list[str] = []
        y_vals: list[float] = []
        for col, disp in channel_map:
            for val in sub[col].tolist():
                x_vals.append(disp)
                y_vals.append(float(val))
        fig.add_trace(
            go.Box(
                x=x_vals,
                y=y_vals,
                name=CATEGORY_SHORT_LABELS[cat],
                marker_color=PLOT_CATEGORY_COLORS[cat],
                boxpoints="all",
                jitter=0.25,
                pointpos=0.0,
            )
        )

    _apply_light_layout(fig, cfg["title"], height=375)
    fig.update_layout(
        boxmode="group",
        margin=dict(l=55, r=20, t=92, b=48),
        legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0.5, xanchor="center"),
    )
    fig.update_xaxes(title_text=cfg["xaxis"], linecolor="#D4D4D8")
    fig.update_yaxes(title_text="Nilai Rata-Rata ROI", showgrid=True, gridcolor="#F1F5F9", linecolor="#D4D4D8")
    return fig


def build_lab_boxplot(features_df: pd.DataFrame) -> go.Figure:
    """Wrapper kompatibilitas untuk boxplot rata-rata CIE L*a*b*."""
    return build_color_boxplot(features_df, "Lab")


def build_glcm_comparison_chart(features_df: pd.DataFrame) -> go.Figure:
    """Grid 2x3 subplot GLCM dengan sumbu Y independen berlabel di setiap panel."""
    params = [
        ("GLCM_contrast", "Contrast (Kontras)"),
        ("GLCM_homogeneity", "Homogeneity (Kehalusan)"),
        ("GLCM_energy", "Energy (Keteraturan)"),
        ("GLCM_correlation", "Correlation (Korelasi)"),
        ("GLCM_entropy", "Entropy (Kompleksitas)"),
    ]
    means_df = features_df.groupby("category")[[p[0] for p in params]].mean()

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=[p[1] for p in params] + [""],
        vertical_spacing=0.24,
        horizontal_spacing=0.10,
    )

    for idx, (col_name, _) in enumerate(params):
        r = (idx // 3) + 1
        c = (idx % 3) + 1
        y_vals = [float(means_df.loc[cat, col_name]) if cat in means_df.index else 0.0 for cat in CATEGORIES]
        y_max = max(y_vals) if y_vals else 1.0
        pad_top = y_max * 1.25 if y_max > 0 else 1.0

        for cat_idx, cat in enumerate(CATEGORIES):
            if cat not in means_df.index:
                continue
            val = float(means_df.loc[cat, col_name])
            fig.add_trace(
                go.Bar(
                    x=[CATEGORY_SHORT_LABELS[cat]],
                    y=[val],
                    name=CATEGORY_SHORT_LABELS[cat],
                    legendgroup=cat,
                    showlegend=(idx == 0),
                    marker_color=PLOT_CATEGORY_COLORS[cat],
                    text=[f"{val:.2f}"],
                    textposition="outside",
                    cliponaxis=False,
                ),
                row=r,
                col=c,
            )

        fig.update_xaxes(showgrid=False, linecolor="#D4D4D8", row=r, col=c)
        fig.update_yaxes(
            range=[0, pad_top],
            showgrid=True,
            gridcolor="#F1F5F9",
            linecolor="#D4D4D8",
            showticklabels=True,
            row=r,
            col=c,
        )

    # Panel ke-6 kosong sepenuhnya sebagai area bersih
    fig.update_xaxes(visible=False, row=2, col=3)
    fig.update_yaxes(visible=False, row=2, col=3)

    _apply_light_layout(fig, "Perbandingan 5 Parameter Tekstur Haralick GLCM (Skala Independen per Panel)", height=575)
    fig.update_layout(
        barmode="group",
        margin=dict(l=50, r=20, t=128, b=40),
        legend=dict(
            orientation="h",
            y=1.08,
            yanchor="bottom",
            x=0.5,
            xanchor="center",
            bgcolor="rgba(255,255,255,0.95)",
        ),
    )
    return fig


def build_pca_comparison_charts(
    pca_color_df: pd.DataFrame,
    pca_color_var: tuple[float, float],
    pca_comb_df: pd.DataFrame,
    pca_comb_var: tuple[float, float],
) -> tuple[go.Figure, go.Figure]:
    """Membangun dua grafik PCA 2D dengan label titik anti-tumpuk dan judul aman."""
    text_positions = ["top center", "bottom right", "middle left"]

    def _single_pca(df_pca: pd.DataFrame, title_str: str) -> go.Figure:
        fig = go.Figure()
        for cat in CATEGORIES:
            sub = df_pca[df_pca["category"] == cat].reset_index(drop=True)
            if sub.empty:
                continue
            pos_list = [text_positions[i % len(text_positions)] for i in range(len(sub))]
            fig.add_trace(
                go.Scatter(
                    x=sub["PC1"],
                    y=sub["PC2"],
                    mode="markers+text",
                    name=CATEGORY_SHORT_LABELS[cat],
                    text=sub["sample_id"],
                    textposition=pos_list,
                    textfont=dict(size=10, color="#18181B"),
                    marker=dict(size=11, color=PLOT_CATEGORY_COLORS[cat], line=dict(width=1, color="#FFFFFF")),
                    cliponaxis=False,
                )
            )

        x_min, x_max = float(df_pca["PC1"].min()), float(df_pca["PC1"].max())
        y_min, y_max = float(df_pca["PC2"].min()), float(df_pca["PC2"].max())
        x_pad = max((x_max - x_min) * 0.22, 0.8)
        y_pad = max((y_max - y_min) * 0.22, 0.8)

        _apply_light_layout(fig, title_str, height=415)
        fig.update_layout(
            margin=dict(l=50, r=25, t=108, b=45),
            legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0.5, xanchor="center"),
        )
        fig.update_xaxes(
            title_text="PC1",
            range=[x_min - x_pad, x_max + x_pad],
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=True,
            zerolinecolor="#E4E4E7",
            linecolor="#D4D4D8",
        )
        fig.update_yaxes(
            title_text="PC2",
            range=[y_min - y_pad, y_max + y_pad],
            showgrid=True,
            gridcolor="#F1F5F9",
            zeroline=True,
            zerolinecolor="#E4E4E7",
            linecolor="#D4D4D8",
        )
        return fig

    fig_color = _single_pca(
        pca_color_df,
        f"PCA 2D: Warna Saja (CIE Lab)<br><sup>Variansi dijelaskan: {pca_color_var[0]:.1f}% + {pca_color_var[1]:.1f}%</sup>",
    )
    fig_comb = _single_pca(
        pca_comb_df,
        f"PCA 2D: Warna + Tekstur (CIE Lab + GLCM)<br><sup>Variansi dijelaskan: {pca_comb_var[0]:.1f}% + {pca_comb_var[1]:.1f}%</sup>",
    )
    return fig_color, fig_comb


def build_fdr_ranking_chart(separability_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Bar chart horizontal Top-N FDR yang DIJAMIN terurut menurun dari atas ke bawah."""
    top_df = separability_df.sort_values("fdr", ascending=False).head(top_n).copy()
    top_df["display_label"] = top_df["feature"].map(format_feature_label)

    # Balik urutan untuk bar horizontal sehingga peringkat #1 berada paling atas
    ordered_df = top_df.iloc[::-1].reset_index(drop=True)
    y_order = ordered_df["display_label"].tolist()

    fig = go.Figure()
    seen_groups: set[str] = set()
    for _, row in ordered_df.iterrows():
        grp = str(row["group"])
        show_leg = grp not in seen_groups
        seen_groups.add(grp)
        fig.add_trace(
            go.Bar(
                x=[float(row["fdr"])],
                y=[row["display_label"]],
                orientation="h",
                name=grp,
                legendgroup=grp,
                showlegend=show_leg,
                marker_color=PLOT_GROUP_COLORS.get(grp, "#52525B"),
                text=[f"{float(row['fdr']):.1f}"],
                textposition="outside",
                cliponaxis=False,
            )
        )

    max_fdr = float(ordered_df["fdr"].max()) if not ordered_df.empty else 1.0
    _apply_light_layout(fig, "Top-10 Fitur Paling Diskriminatif (Diurutkan Menurun)", height=420)
    fig.update_layout(
        barmode="overlay",
        margin=dict(l=20, r=55, t=108, b=48),
        legend=dict(
            orientation="h",
            y=1.04,
            yanchor="bottom",
            x=0.5,
            xanchor="center",
            bgcolor="rgba(255,255,255,0.95)",
        ),
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=y_order,
        title_text="",
        automargin=True,
        linecolor="#D4D4D8",
    )
    fig.update_xaxes(
        title_text="Fisher Discriminant Ratio (FDR)",
        range=[0, max_fdr * 1.18],
        showgrid=True,
        gridcolor="#F1F5F9",
        linecolor="#D4D4D8",
    )
    return fig
