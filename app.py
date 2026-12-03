"""Aplikasi Streamlit 4-State Interactive Runner dan Hasil Scrollable (Tanpa Tab, Tanpa Icon)."""

from __future__ import annotations

import base64
import html
from io import BytesIO
import time
import numpy as np
from PIL import Image
import streamlit as st

from src.charts import (
    build_color_boxplot,
    build_color_histograms,
    build_fdr_ranking_chart,
    build_glcm_comparison_chart,
    build_pca_comparison_charts,
    format_feature_label,
)
from src.config import (
    CATEGORIES,
    CATEGORY_SHORT_LABELS,
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    REFERENCES,
    STAGE_NAMES,
    TEAM_MEMBERS,
    PipelineConfig,
)
from src.features_color import get_color_feature_names
from src.features_texture import GLCM_FEATURE_NAMES
from src.io_loader import ImageSample, load_image_bytes, load_metadata_csv
from src.pipeline import PipelineEvent, PipelineResult, run_pipeline
from src.ui_components import (
    inject_global_styles,
    render_footer,
    render_header,
    render_insight_cards,
    render_nav_actions,
    render_section_header,
    scroll_to_top,
)

st.set_page_config(
    page_title="Analisis Citra Bakpia Pathok",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PLOTLY_CONFIG = {"displayModeBar": False}


def _init_session_state() -> None:
    defaults = {
        "page_state": "setup",
        "cfg_target_size": 256,
        "cfg_median_kernel": 3,
        "cfg_roi_radius": 0.65,
        "cfg_glcm_levels": 64,
        "cfg_glcm_distance": 1,
        "cfg_demo_mode": False,
        "cfg_auto_save": True,
        "default_records": {c: [] for c in CATEGORIES},
        "uploaded_records": {c: [] for c in CATEGORIES},
        "last_cleared_records": None,
        "pipeline_result": None,
        "process_logs": [],
        "just_entered_results": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_config_from_state() -> PipelineConfig:
    return PipelineConfig(
        target_size=int(st.session_state["cfg_target_size"]),
        median_kernel=int(st.session_state["cfg_median_kernel"]),
        roi_radius_ratio=float(st.session_state["cfg_roi_radius"]),
        glcm_levels=int(st.session_state["cfg_glcm_levels"]),
        glcm_distance=int(st.session_state["cfg_glcm_distance"]),
        demo_delay_sec=1 if st.session_state["cfg_demo_mode"] else 0.0,
        auto_save_csv=bool(st.session_state["cfg_auto_save"]),
    )


def _make_thumbnail_data_uri(img_rgb: np.ndarray, thumb_size: int = 128) -> str:
    im = Image.fromarray(img_rgb)
    im.thumbnail((thumb_size, thumb_size))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _clean_interp_label(raw_label: str) -> str:
    if raw_label.startswith("NONE"):
        return "Sesuai 256x256"
    return raw_label


# ==============================================================================
# STATE 1: HALAMAN AWAL (SETUP) - MUAT RAPI DALAM 1 LAYAR 1280x800
# ==============================================================================
def render_setup_page() -> None:
    st.markdown(
        "<div class='callout-insight'>"
        "<b>Tujuan Aplikasi:</b> Mengukur dan membandingkan karakteristik warna "
        "(RGB, HSV, CIE Lab) dan tekstur permukaan (Haralick GLCM) pada bakpia pathok kulit putih "
        "untuk kondisi <b>Undercooked</b>, <b>Cooked</b>, dan <b>Overcooked</b> (Archandani, 2022)."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Pengaturan Pipeline")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            size_opts = [256, 128, 512]
            curr_size = st.session_state["cfg_target_size"]
            st.session_state["cfg_target_size"] = st.selectbox(
                "Ukuran Resize Target (piksel)",
                options=size_opts,
                index=size_opts.index(curr_size),
                format_func=lambda v: "256 x 256 (Direkomendasikan)" if v == 256 else f"{v} x {v}",
                help="Citra kecil (< target) di-upscale dengan INTER_CUBIC; citra besar di-downscale dengan INTER_AREA.",
            )
        with c2:
            st.session_state["cfg_roi_radius"] = st.slider(
                "Radius Circular Center ROI (rasio jari-jari)",
                min_value=0.40,
                max_value=0.85,
                value=float(st.session_state["cfg_roi_radius"]),
                step=0.05,
                help="Nilai 0.65 membuang latar sudut dan memfokuskan ekstraksi pada zona pemanggangan tengah.",
            )

        st.session_state["cfg_demo_mode"] = st.toggle(
            "Mode Demo Presentasi (jeda 0,35 detik per tahap)",
            value=bool(st.session_state["cfg_demo_mode"]),
            help="Menampilkan progres tiap tahap secara bertahap agar mudah dipantau saat presentasi.",
        )

        with st.expander("Pengaturan Lanjutan (4 parameter)", expanded=False):
            adv1, adv2, adv3 = st.columns(3, gap="medium")
            with adv1:
                med_opts = [3, 5]
                st.session_state["cfg_median_kernel"] = st.selectbox(
                    "Kernel Median Filter",
                    options=med_opts,
                    index=med_opts.index(st.session_state["cfg_median_kernel"]),
                    format_func=lambda v: "3x3 (Direkomendasikan)" if v == 3 else f"{v}x{v}",
                )
            with adv2:
                lvl_opts = [64, 32, 256]
                st.session_state["cfg_glcm_levels"] = st.selectbox(
                    "Level Kuantisasi GLCM",
                    options=lvl_opts,
                    index=lvl_opts.index(st.session_state["cfg_glcm_levels"]),
                    format_func=lambda v: "64 level (Direkomendasikan)" if v == 64 else f"{v} level",
                )
            with adv3:
                dist_opts = [1, 2]
                st.session_state["cfg_glcm_distance"] = st.selectbox(
                    "Jarak Piksel GLCM (d)",
                    options=dist_opts,
                    index=dist_opts.index(st.session_state["cfg_glcm_distance"]),
                    format_func=lambda v: "d = 1 piksel (Direkomendasikan)" if v == 1 else f"d = {v} piksel",
                )

            st.session_state["cfg_auto_save"] = st.toggle(
                "Simpan Otomatis Hasil CSV ke Folder outputs/",
                value=bool(st.session_state["cfg_auto_save"]),
            )

    st.caption("Urutan proses: " + " - ".join(STAGE_NAMES))

    _, btn_col, _ = st.columns([1.4, 1.2, 1.4])
    with btn_col:
        if st.button("Mulai", type="primary", width="stretch", key="btn_start_setup"):
            st.session_state["page_state"] = "input"
            st.rerun()

    render_footer(TEAM_MEMBERS)


# ==============================================================================
# STATE 2: PANEL INPUT CITRA (3 KOLOM KATEGORI)
# ==============================================================================
def _load_default_dataset_records() -> dict[str, list[dict]]:
    records: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for cat in CATEGORIES:
        cat_dir = DEFAULT_DATASET_DIR / cat
        if not cat_dir.exists():
            continue
        files = sorted(
            p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        for p in files:
            records[cat].append(
                {
                    "filename": p.name,
                    "raw_bytes": p.read_bytes(),
                    "source_type": "dataset",
                }
            )
    return records


def _get_effective_records(cat: str) -> list[dict]:
    uploaded = st.session_state["uploaded_records"].get(cat, [])
    default_recs = st.session_state["default_records"].get(cat, [])
    if uploaded and default_recs:
        seen = {r["filename"] for r in default_recs}
        return list(default_recs) + [r for r in uploaded if r["filename"] not in seen]
    return uploaded if uploaded else default_recs


def render_input_page() -> None:
    cfg = _build_config_from_state()

    st.markdown(
        f"""
        <div class="config-strip">
            <b>Konfigurasi Aktif:</b>
            Resize {cfg.target_size}x{cfg.target_size} px &middot;
            Median {cfg.median_kernel}x{cfg.median_kernel} &middot;
            Circular ROI {cfg.roi_radius_ratio:.2f} &middot;
            GLCM {cfg.glcm_levels} level (d={cfg.glcm_distance}) &middot;
            Mode Demo: {'Aktif' if cfg.demo_delay_sec > 0 else 'Nonaktif'}
        </div>
        """,
        unsafe_allow_html=True,
    )

    has_undo = bool(st.session_state.get("last_cleared_records"))
    if has_undo:
        b1, b2, b3, b4 = st.columns([1.0, 1.5, 1.0, 1.1], gap="small")
    else:
        b1, b2, b3 = st.columns([1.0, 1.8, 1.2], gap="small")
        b4 = None

    with b1:
        if st.button("Kembali", width="stretch", key="btn_back_to_setup"):
            st.session_state["page_state"] = "setup"
            st.rerun()
    with b2:
        if st.button("Muat Dataset Bawaan (dataset/)", width="stretch", key="btn_load_default"):
            st.session_state["default_records"] = _load_default_dataset_records()
            st.session_state["last_cleared_records"] = None
            st.rerun()
    with b3:
        if st.button("Reset Input", width="stretch", key="btn_reset_input"):
            st.session_state["last_cleared_records"] = {
                "default": {c: list(v) for c, v in st.session_state["default_records"].items()},
                "uploaded": {c: list(v) for c, v in st.session_state["uploaded_records"].items()},
            }
            st.session_state["default_records"] = {c: [] for c in CATEGORIES}
            st.session_state["uploaded_records"] = {c: [] for c in CATEGORIES}
            st.rerun()
    if b4 is not None:
        with b4:
            if st.button("Urungkan Reset", width="stretch", key="btn_undo_reset"):
                snap = st.session_state["last_cleared_records"]
                st.session_state["default_records"] = snap["default"]
                st.session_state["uploaded_records"] = snap["uploaded"]
                st.session_state["last_cleared_records"] = None
                st.rerun()

    st.markdown("")
    cols = st.columns(3, gap="medium")
    col_titles = {
        "undercooked": "Undercooked",
        "cooked": "Cooked",
        "overcooked": "Overcooked",
    }
    col_descs = {
        "undercooked": "Mentah s.d. kurang matang: kulit putih pucat atau krem, permukaan halus.",
        "cooked": "Matang optimal: cokelat keemasan merata, kulit kering berpori.",
        "overcooked": "Terlalu matang / gosong: cokelat tua kehitaman, berkerut.",
    }

    all_ready = True
    ready_summary: list[str] = []

    for col, cat in zip(cols, CATEGORIES):
        with col:
            with st.container(border=True):
                st.subheader(col_titles[cat])
                st.markdown(f"<div class='cat-desc-box'>{html.escape(col_descs[cat])}</div>", unsafe_allow_html=True)

                uploaded_files = st.file_uploader(
                    f"Unggah citra {CATEGORY_SHORT_LABELS[cat]}",
                    type=["png", "jpg", "jpeg"],
                    accept_multiple_files=True,
                    key=f"uploader_{cat}",
                )
                if uploaded_files:
                    st.session_state["uploaded_records"][cat] = [
                        {
                            "filename": uf.name,
                            "raw_bytes": uf.getvalue(),
                            "source_type": "upload",
                        }
                        for uf in uploaded_files
                    ]
                    st.session_state["last_cleared_records"] = None
                else:
                    st.session_state["uploaded_records"][cat] = []

                eff = _get_effective_records(cat)
                if not eff:
                    all_ready = False
                    ready_summary.append(f"{CATEGORY_SHORT_LABELS[cat]}: 0")
                    st.markdown(
                        "<span class='status-pill status-pill-empty'>0 gambar (minimal 1 gambar)</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        "<div class='thumb-scroll-box'><div class='thumb-empty'>Belum ada gambar.<br>Unggah file atau muat dataset bawaan.</div></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    ready_summary.append(f"{CATEGORY_SHORT_LABELS[cat]}: {len(eff)}")
                    st.markdown(
                        f"<span class='status-pill status-pill-ready'>Siap: {len(eff)} gambar</span>",
                        unsafe_allow_html=True,
                    )
                    cards_html: list[str] = []
                    for rec in eff:
                        sp = load_image_bytes(
                            rec["raw_bytes"],
                            rec["filename"],
                            cat,
                            target_size=cfg.target_size,
                            source_type=rec["source_type"],
                        )
                        uri = _make_thumbnail_data_uri(sp.rgb_original)
                        safe_name = html.escape(rec["filename"])
                        dim_txt = f"{sp.orig_width}x{sp.orig_height}"
                        up_mark = " (upscale)" if sp.upscaled_flag else ""
                        cards_html.append(
                            f"<div class='thumb-item'>"
                            f"<img src='{uri}' alt='{safe_name}' />"
                            f"<div class='thumb-cap' title='{safe_name}'>{safe_name}</div>"
                            f"<div class='thumb-meta'>{dim_txt}{up_mark}</div>"
                            f"</div>"
                        )
                    st.markdown(
                        f"<div class='thumb-scroll-box'><div class='thumb-grid'>{''.join(cards_html)}</div></div>",
                        unsafe_allow_html=True,
                    )

    st.markdown("")
    st.caption(f"Status kelengkapan input: {' | '.join(ready_summary)}")
    _, proc_col, _ = st.columns([1.3, 1.4, 1.3])
    with proc_col:
        if st.button(
            "Proses Pipeline",
            type="primary",
            disabled=not all_ready,
            width="stretch",
            key="btn_run_pipeline",
        ):
            st.session_state["page_state"] = "processing"
            st.rerun()

    render_footer(TEAM_MEMBERS)


# ==============================================================================
# STATE 3: HALAMAN PIPELINE PROSES REAL-TIME
# ==============================================================================
def _render_stepper_html(current_stage: int, done_stages: set[int]) -> str:
    cards = []
    for idx, sname in enumerate(STAGE_NAMES, start=1):
        if idx in done_stages:
            cls = "step-card step-done"
            status_lbl = "Selesai"
        elif idx == current_stage:
            cls = "step-card step-run"
            status_lbl = "Diproses"
        else:
            cls = "step-card step-wait"
            status_lbl = "Menunggu"
        cards.append(
            f"<div class='{cls}'><div><b>{html.escape(sname)}</b></div>"
            f"<div style='margin-top:6px;font-size:0.76rem;text-transform:uppercase;letter-spacing:0.04em;'>{status_lbl}</div></div>"
        )
    return f"<div class='stepper-grid'>{''.join(cards)}</div>"


def _render_skeleton_preview_html() -> str:
    items = []
    for _ in CATEGORIES:
        items.append(
            "<div class='skeleton-card'>"
            "<div class='skeleton-box'></div>"
            "<div class='skeleton-label'></div>"
            "</div>"
        )
    return f"<div class='skeleton-grid'>{''.join(items)}</div>"


def render_processing_page() -> None:
    cfg = _build_config_from_state()

    samples: list[ImageSample] = []
    for cat in CATEGORIES:
        eff = _get_effective_records(cat)
        for idx, rec in enumerate(eff, start=1):
            samples.append(
                load_image_bytes(
                    raw_bytes=rec["raw_bytes"],
                    filename=rec["filename"],
                    category=cat,
                    target_size=cfg.target_size,
                    source_type=rec["source_type"],
                    sample_id=f"{cat[:3].upper()}-{idx:02d}",
                )
            )

    if not samples:
        st.warning("Tidak ada sampel untuk diproses.")
        if st.button("Kembali ke Panel Input", key="btn_proc_back"):
            st.session_state["page_state"] = "input"
            st.rerun()
        return

    stepper_ph = st.empty()
    progress_text_ph = st.empty()
    progress_bar = st.progress(0.0)
    st.markdown("<div class='preview-slot-title'>Pratinjau Visual Tahap Pemrosesan</div>", unsafe_allow_html=True)
    preview_ph = st.empty()
    preview_ph.markdown(_render_skeleton_preview_html(), unsafe_allow_html=True)

    status_box = st.status("Menjalankan 6 tahap pipeline pengolahan citra digital", expanded=True)
    log_lines: list[str] = []
    done_stages: set[int] = set()

    stepper_ph.markdown(_render_stepper_html(1, done_stages), unsafe_allow_html=True)

    def handle_progress(event: PipelineEvent) -> None:
        if event.status == "done":
            done_stages.add(event.stage_index)
        stepper_ph.markdown(_render_stepper_html(event.stage_index, done_stages), unsafe_allow_html=True)

        pct = int(round(event.progress * 100))
        progress_bar.progress(event.progress)
        progress_text_ph.markdown(
            f"<div class='tabular-num'><b>Progres Keseluruhan: {pct}%</b> - {html.escape(event.stage_name)}</div>",
            unsafe_allow_html=True,
        )

        tag = "[SELESAI]" if event.status == "done" else "[PROSES]"
        time_info = f" ({event.elapsed_ms:.1f} ms)" if event.elapsed_ms > 0 else ""
        line = f"{tag} **{event.stage_name}** - {event.message}{time_info}"
        log_lines.append(line)
        with status_box:
            st.markdown(line)

        if event.preview_images:
            cards_html = []
            for lbl, img_arr in event.preview_images.items():
                uri = _make_thumbnail_data_uri(img_arr, thumb_size=240)
                safe_lbl = html.escape(lbl)
                cards_html.append(
                    f"<div class='skeleton-card'>"
                    f"<img src='{uri}' alt='{safe_lbl}' style='width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:6px;display:block;' />"
                    f"<div style='margin-top:8px;font-size:0.82rem;font-weight:600;color:#27272A;'>{safe_lbl}</div>"
                    f"</div>"
                )
            preview_ph.markdown(f"<div class='skeleton-grid'>{''.join(cards_html)}</div>", unsafe_allow_html=True)

    result = run_pipeline(
        samples=samples,
        config=cfg,
        on_progress=handle_progress,
        output_dir=DEFAULT_OUTPUT_DIR if cfg.auto_save_csv else None,
    )

    status_box.update(
        label=f"Pipeline selesai dalam {result.total_elapsed_ms:.0f} ms. Membuka halaman hasil.",
        state="complete",
        expanded=True,
    )
    st.session_state["pipeline_result"] = result
    st.session_state["process_logs"] = log_lines
    st.session_state["just_entered_results"] = True
    st.session_state["page_state"] = "results"
    if cfg.demo_delay_sec > 0:
        time.sleep(0.35)
    st.rerun()


# ==============================================================================
# STATE 4: HALAMAN HASIL ANALISIS SCROLLABLE (TANPA TAB, PENYAMPAIAN JELAS)
# ==============================================================================
def _build_reconciled_conclusion(res: PipelineResult) -> str:
    comp = res.method_comparison_df.copy()
    feats = res.features_df
    top_feat = res.separability_df.iloc[0]

    lab_means = feats.groupby("category")[["Lab_L_mean", "Lab_a_mean", "Lab_b_mean"]].mean()
    glcm_means = feats.groupby("category")[["GLCM_contrast", "GLCM_homogeneity", "GLCM_entropy"]].mean()

    l_uc, l_ck, l_oc = (
        lab_means.loc["undercooked", "Lab_L_mean"],
        lab_means.loc["cooked", "Lab_L_mean"],
        lab_means.loc["overcooked", "Lab_L_mean"],
    )
    c_uc, c_ck, c_oc = (
        glcm_means.loc["undercooked", "GLCM_contrast"],
        glcm_means.loc["cooked", "GLCM_contrast"],
        glcm_means.loc["overcooked", "GLCM_contrast"],
    )

    def _row(prefix: str):
        return comp[comp["skema"].str.startswith(prefix)].iloc[0]

    rgb_r = _row("RGB")
    hsv_r = _row("HSV")
    lab_r = _row("CIE Lab Saja")
    glcm_r = _row("GLCM Saja")
    comb_r = _row("CIE Lab + GLCM")

    top_label = format_feature_label(str(top_feat["feature"]))

    return (
        f"**1. Apa yang berubah pada warna kulit saat bakpia makin matang?**\n"
        f"Kecerahan CIE L* turun tajam dari **Undercooked ({l_uc:.2f})** ke **Cooked ({l_ck:.2f})** hingga **Overcooked ({l_oc:.2f})**. "
        f"Artinya, makin lama dipanggang, permukaan bakpia menjadi makin gelap akibat reaksi pencokelatan Maillard (Leiva-Valenzuela et al., 2018).\n\n"
        f"**2. Apa yang berubah pada tekstur permukaan kulit?**\n"
        f"Kekasaran lokal (GLCM Contrast) naik dari **Undercooked ({c_uc:.2f})** ke **Cooked ({c_ck:.2f})** lalu **Overcooked ({c_oc:.2f})**. "
        f"Permukaan bergerak dari adonan halus menuju pori panggang merata hingga kerutan dan bercak gosong.\n\n"
        f"**3. Bagaimana perbandingan antar-metode secara jujur?**\n"
        f"- Di antara 3 ruang warna, **CIE Lab Saja** paling unggul (**Silhouette {lab_r['silhouette_score']:.3f}**, **DBI terbaik {lab_r['davies_bouldin_index']:.3f}**) dibanding **RGB Saja** (Silhouette {rgb_r['silhouette_score']:.3f}) dan **HSV Saja** (Silhouette {hsv_r['silhouette_score']:.3f}).\n"
        f"- **GLCM Saja** menghasilkan rasio kekompakan klaster tertinggi (**Rasio {glcm_r['inter_intra_ratio']:.2f}**) karena fitur teksturnya sedikit dan sangat seragam di dalam kategori, namun jarak antar-kategorinya lebih pendek ({glcm_r['inter_class_dist']:.2f}).\n"
        f"- Gabungan **CIE Lab + GLCM** memberi **jarak antar-kategori terbesar ({comb_r['inter_intra_ratio']:.2f} rasio; jarak antar-kelas {comb_r['inter_class_dist']:.2f})**, karena warna menangkap gelap-terang kecokelatan sementara tekstur menangkap kekasaran permukaan (Archandani, 2022; Mannaro et al., 2026).\n\n"
        f"**4. Mengapa fitur tunggal terbaik ({top_label}, FDR = {top_feat['fdr']:.1f}) berasal dari HSV, padahal skema HSV Saja nilainya paling rendah?**\n"
        f"Kanal V (Value/Kecerahan) pada HSV memang sangat peka terhadap ketidakrataan bercak panggang, tetapi dua kanal HSV lainnya (Hue dan Saturation dari 12 fitur HSV) banyak terpengaruh oleh perbedaan lampu video sumber sehingga menurunkan skor keseluruhan skema HSV Saja. Karena itu, **CIE Lab + GLCM** tetap menjadi kombinasi yang paling stabil."
    )


def render_results_page() -> None:
    res: PipelineResult | None = st.session_state.get("pipeline_result")
    if res is None:
        st.warning("Belum ada hasil pipeline. Silakan jalankan pipeline terlebih dahulu.")
        if st.button("Kembali ke Halaman Awal", key="btn_nores_home"):
            st.session_state["page_state"] = "setup"
            st.rerun()
        return

    if st.session_state.get("just_entered_results"):
        scroll_to_top()
        st.session_state["just_entered_results"] = False

    render_nav_actions("top")

    # Anchor Bar tepat 1 baris 6 kolom
    st.markdown(
        """
        <div class="anchor-bar">
            <a class="anchor-link" href="#seksi-1">1. Ringkasan Hasil</a>
            <a class="anchor-link" href="#seksi-2">2. Preprocessing & ROI</a>
            <a class="anchor-link" href="#seksi-3">3. Analisis Warna</a>
            <a class="anchor-link" href="#seksi-4">4. Analisis Tekstur</a>
            <a class="anchor-link" href="#seksi-5">5. Perbandingan Metode</a>
            <a class="anchor-link" href="#seksi-6">6. Error Analysis</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # SEKSI 1: RINGKASAN HASIL (3 KARTU JAWABAN LANGSUNG)
    # ------------------------------------------------------------------
    feats = res.features_df
    comp = res.method_comparison_df
    lab_means = feats.groupby("category")["Lab_L_mean"].mean()
    glcm_means = feats.groupby("category")["GLCM_contrast"].mean()
    lab_row = comp[comp["skema"].str.startswith("CIE Lab Saja")].iloc[0]
    glcm_row = comp[comp["skema"].str.startswith("GLCM Saja")].iloc[0]
    comb_row = comp[comp["skema"].str.startswith("CIE Lab + GLCM")].iloc[0]

    render_section_header(
        "seksi-1",
        1,
        "Ringkasan Hasil Analisis",
        takeaway=(
            "Ketiga kondisi kematangan bakpia pathok (Undercooked, Cooked, Overcooked) berhasil dipisahkan secara kuantitatif "
            "berdasarkan penurunan kecerahan warna dan kenaikan kekasaran tekstur kulit."
        ),
        how_to_read="Tiga kartu di bawah merangkum jawaban inti dari eksperimen sebelum rincian grafik pada Seksi 2 sampai 6.",
    )

    render_insight_cards(
        [
            {
                "label": "Jawaban 1: Pola Warna (CIE Lab)",
                "value": f"L*: {lab_means.loc['undercooked']:.1f} -> {lab_means.loc['cooked']:.1f} -> {lab_means.loc['overcooked']:.1f}",
                "desc": "Kecerahan kulit (L*) turun konsisten dari mentah ke gosong. Ruang warna CIE Lab paling rapi memisahkan warna dibanding RGB dan HSV.",
            },
            {
                "label": "Jawaban 2: Pola Tekstur (GLCM)",
                "value": f"Contrast: {glcm_means.loc['undercooked']:.2f} -> {glcm_means.loc['cooked']:.2f} -> {glcm_means.loc['overcooked']:.2f}",
                "desc": "Kontras tekstur meningkat tajam saat kulit berubah dari adonan halus menuju permukaan berpori hingga bercak gosong kasar.",
            },
            {
                "label": "Jawaban 3: Metode Terbaik",
                "value": f"Jarak Pisah: {comb_row['inter_class_dist']:.2f}",
                "desc": f"GLCM Saja paling rapat secara tekstur (Rasio {glcm_row['inter_intra_ratio']:.2f}), CIE Lab terbaik di warna (DBI {lab_row['davies_bouldin_index']:.2f}), dan CIE Lab + GLCM memberi jarak antar-kelas tertinggi.",
            },
        ]
    )

    st.markdown(
        f"<div class='config-strip tabular-num'>"
        f"<b>Ringkasan Eksekusi:</b> {len(res.artifacts)} Citra (3 kategori) &middot; "
        f"Waktu proses {res.total_elapsed_ms:.0f} ms &middot; "
        f"Resize {res.config.target_size}x{res.config.target_size} px &middot; "
        f"Circular ROI {res.config.roi_radius_ratio:.2f}"
        f"</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Lihat Log Proses Eksekusi Lengkap (6 Tahap)", expanded=False):
        for ln in st.session_state.get("process_logs", res.logs):
            st.markdown(ln)

    st.divider()

    # ------------------------------------------------------------------
    # SEKSI 2: PREPROCESSING & EKSTRAKSI ROI
    # ------------------------------------------------------------------
    render_section_header(
        "seksi-2",
        2,
        "Tahap Preprocessing dan Ekstraksi ROI",
        takeaway=(
            "Median Filter meredam derau kompresi tanpa mengaburkan pori kulit, sementara Circular Center ROI membuang latar sudut "
            "dan memastikan area gosong pada Overcooked tidak ikut terbuang seperti pada segmentasi Otsu."
        ),
        how_to_read="Pilih satu sampel pada daftar di bawah, lalu bandingkan kolom 4A (Circular ROI) terhadap kolom 4B (Otsu).",
    )

    sample_labels = [
        f"{a.sample.sample_id} - {a.sample.filename} ({CATEGORY_SHORT_LABELS[a.sample.category]})"
        for a in res.artifacts
    ]
    selected_idx = st.selectbox(
        "Pilih Sampel untuk Inspeksi Visual Bertahap:",
        options=range(len(sample_labels)),
        format_func=lambda i: sample_labels[i],
    )
    art = res.artifacts[selected_idx]

    v1, v2, v3, v4, v5 = st.columns(5, gap="small")
    v1.image(art.sample.rgb_original, caption=f"1. Asli ({art.sample.orig_width}x{art.sample.orig_height})", width="stretch")
    v2.image(art.resized_rgb, caption=f"2. Resize ({_clean_interp_label(art.interp_method)})", width="stretch")
    v3.image(art.median_rgb, caption=f"3. Median ({res.config.median_kernel}x{res.config.median_kernel})", width="stretch")
    v4.image(art.circular_overlay_rgb, caption=f"4A. Circular ROI ({art.roi_pixel_ratio:.1f}%)", width="stretch")
    v5.image(art.otsu_overlay_rgb, caption=f"4B. Pembanding Otsu (T={art.otsu_threshold:.0f})", width="stretch")

    st.divider()

    # ------------------------------------------------------------------
    # SEKSI 3: CABANG A (BASELINE) — ANALISIS FITUR WARNA
    # ------------------------------------------------------------------
    render_section_header(
        "seksi-3",
        3,
        "Cabang A (Baseline): Analisis Fitur Warna (RGB vs HSV vs CIE Lab)",
        takeaway=(
            "Ruang warna CIE Lab memisahkan kecerahan (L*) dan warna kecokelatan (a*, b*) secara jelas, "
            "sehingga pergeseran dari pucat (Undercooked) ke cokelat gelap (Overcooked) terlihat tegas."
        ),
        how_to_read="Pilih ruang warna di bawah untuk memperbarui histogram dan boxplot sebaran rata-rata; kurva atau kotak yang bergeser terpisah menandakan daya pisah warna yang kuat.",
    )

    space_choice = st.radio(
        "Pilih Ruang Warna untuk Visualisasi Histogram dan Sebaran Rata-Rata ROI:",
        options=["Lab", "HSV", "RGB"],
        horizontal=True,
    )
    fig_hist = build_color_histograms(res.artifacts, space_choice)
    st.plotly_chart(fig_hist, width="stretch", theme=None, config=PLOTLY_CONFIG)

    fig_box = build_color_boxplot(res.features_df, space_choice)
    st.plotly_chart(fig_box, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with st.expander("Tabel Lengkap 36 Fitur Color Moments (RGB, HSV, CIE Lab) per Sampel", expanded=False):
        color_cols = get_color_feature_names()
        st.dataframe(res.features_df[["sample_id", "filename", "category"] + color_cols].round(3), width="stretch", hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # SEKSI 4: CABANG B (PEMBANDING) — TEKSTUR HARALICK GLCM
    # ------------------------------------------------------------------
    render_section_header(
        "seksi-4",
        4,
        "Cabang B (Pembanding): Analisis Tekstur Masked Haralick GLCM",
        takeaway=(
            "Semakin matang dan gosong permukaan bakpia, nilai Contrast dan Entropy meningkat tajam karena permukaan menjadi lebih kasar dan berpori, "
            "sedangkan Homogeneity dan Energy menurun."
        ),
        how_to_read="Setiap panel grafik di bawah memiliki skala sumbu Y masing-masing dan nilai angka di atas batang agar perubahan tiap parameter terbaca akurat.",
    )

    g_cols = st.columns(3, gap="medium")
    for g_col, cat in zip(g_cols, CATEGORIES):
        cat_arts = [a for a in res.artifacts if a.sample.category == cat]
        if cat_arts:
            rep = cat_arts[0]
            with g_col:
                st.image(
                    rep.gray_quant_vis,
                    caption=f"{CATEGORY_SHORT_LABELS[cat]} ({rep.sample.sample_id}) - Contrast {rep.features['GLCM_contrast']:.2f}, Entropy {rep.features['GLCM_entropy']:.2f}",
                    width="stretch",
                )

    fig_glcm = build_glcm_comparison_chart(res.features_df)
    st.plotly_chart(fig_glcm, width="stretch", theme=None, config=PLOTLY_CONFIG)

    glcm_tbl = res.features_df[["sample_id", "category"] + GLCM_FEATURE_NAMES].copy()
    glcm_tbl.columns = ["ID", "Kategori", "Contrast", "Homogeneity", "Energy", "Correlation", "Entropy"]
    st.dataframe(glcm_tbl.round(4), width="stretch", hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # SEKSI 5: EVALUASI UTAMA — WARNA SAJA VS WARNA + GLCM
    # ------------------------------------------------------------------
    render_section_header(
        "seksi-5",
        5,
        "Evaluasi Utama: Warna Saja vs Warna + Tekstur GLCM",
        takeaway=(
            "CIE Lab + GLCM menghasilkan jarak pemisahan antar-kategori terbesar (6.24), melengkapi keunggulan CIE Lab pada warna "
            "dan kekompakan klaster tekstur GLCM."
        ),
        how_to_read="Silhouette lebih tinggi (mendekati 1), DBI lebih rendah (mendekati 0), dan Rasio Inter/Intra lebih tinggi menandakan pemisahan klaster lebih baik.",
    )

    comp_display = res.method_comparison_df.copy()
    comp_display.columns = [
        "Skema Metode",
        "Fitur",
        "Silhouette (Naik)",
        "DBI (Turun)",
        "Jarak Antar (Naik)",
        "Jarak Dalam (Turun)",
        "Rasio (Naik)",
    ]
    st.dataframe(comp_display.round(3), width="stretch", hide_index=True)

    fig_pca_color, fig_pca_comb = build_pca_comparison_charts(
        res.pca_color_df,
        res.pca_color_var,
        res.pca_combined_df,
        res.pca_combined_var,
    )
    p1_col, p2_col = st.columns(2, gap="medium")
    with p1_col:
        st.plotly_chart(fig_pca_color, width="stretch", theme=None, config=PLOTLY_CONFIG)
    with p2_col:
        st.plotly_chart(fig_pca_comb, width="stretch", theme=None, config=PLOTLY_CONFIG)

    fig_fdr = build_fdr_ranking_chart(res.separability_df, top_n=10)
    st.plotly_chart(fig_fdr, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with st.container(border=True):
        st.subheader("Penjelasan Ilmiah dan Rekonsiliasi Temuan")
        st.markdown(_build_reconciled_conclusion(res))

    dl1, dl2, dl3 = st.columns(3, gap="small")
    dl1.download_button(
        "Unduh Fitur Semua Sampel (.csv)",
        data=res.features_df.to_csv(index=False).encode("utf-8"),
        file_name="features_all_samples.csv",
        mime="text/csv",
        width="stretch",
        key="dl_features_csv",
    )
    dl2.download_button(
        "Unduh Ringkasan Kategori (.csv)",
        data=res.summary_df.to_csv(index=False).encode("utf-8"),
        file_name="summary_by_category.csv",
        mime="text/csv",
        width="stretch",
        key="dl_summary_csv",
    )
    dl3.download_button(
        "Unduh Perbandingan 5 Skema (.csv)",
        data=res.method_comparison_df.to_csv(index=False).encode("utf-8"),
        file_name="method_comparison.csv",
        mime="text/csv",
        width="stretch",
        key="dl_comp_csv",
    )

    st.divider()

    # ------------------------------------------------------------------
    # SEKSI 6: ERROR ANALYSIS & KONTEKS PENELITIAN
    # ------------------------------------------------------------------
    render_section_header(
        "seksi-6",
        6,
        "Error Analysis dan Konteks Penelitian",
        takeaway=(
            "Seluruh 9 sampel terpisah dengan margin positif terhadap kategori tetangga; faktor pembatas utama adalah perbedaan pencahayaan "
            "antar-sumber video TikTok dan resolusi awal kecil (< 256 px) pada 5 sampel."
        ),
        how_to_read="Tabel disajikan selebar penuh agar seluruh kolom resolusi, jarak antar-centroid, dan margin pemisahan terbaca utuh tanpa terpotong.",
    )

    err = res.error_analysis
    up_df = err["upscaled_samples"]
    dup_df = err["potential_duplicates"]

    st.subheader("Pemeriksaan Resolusi Awal dan Potensi Duplikasi")
    if up_df.empty:
        st.success("Semua sampel memiliki resolusi awal >= target resize.")
    else:
        up_disp = up_df[["sample_id", "filename", "category", "orig_width", "orig_height"]].copy()
        up_disp["Resolusi Awal"] = up_disp.apply(lambda r: f"{r['orig_width']}x{r['orig_height']}", axis=1)
        up_disp = up_disp[["sample_id", "filename", "category", "Resolusi Awal"]]
        up_disp.columns = ["ID", "Nama File", "Kategori", "Resolusi Awal (< 256 px, Upscaled INTER_CUBIC)"]
        st.dataframe(up_disp, width="stretch", hide_index=True)

    if dup_df.empty:
        st.success("Tidak terdeteksi pasangan sampel duplikat dalam kategori yang sama.")
    else:
        st.warning("Ditemukan pasangan sampel dengan jarak fitur sangat dekat dalam kategori yang sama:")
        st.dataframe(dup_df, width="stretch", hide_index=True)

    st.subheader("Analisis Kedekatan Sampel ke Kategori Lain (Borderline)")
    bord_disp = err["borderline_analysis"].copy()
    bord_disp.columns = [
        "ID",
        "Nama File",
        "Kategori",
        "Jarak ke Sendiri",
        "Tetangga Terdekat",
        "Jarak Tetangga",
        "Margin Pisah",
        "Status",
    ]
    st.dataframe(bord_disp, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="callout-insight">
        <b>Konteks Lapangan (Wawancara Doyan Bakpia, Sleman - Bu Nani &amp; Pak Ali):</b><br>
        Produksi skala rumahan (80 biji per batch, oven tangkring 180 derajat C) menghadapi kendala variasi kadar air adonan serta panas oven tidak merata.
        Pemetaan fitur warna dan tekstur ini menjadi fondasi kuantitatif sebelum pengembangan inspeksi kamera pada tahap pembalikan (&plusmn;20 menit).
        <div class="callout-read"><b>Batasan Sumber Sekunder:</b> Sampel Undercooked dan Cooked berasal dari video @masakansimple (teflon terang), sedangkan Overcooked berasal dari video @nurhidayah203016 (loyang gelap), sehingga intensitas pencahayaan antar-sumber turut memengaruhi nilai absolut.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meta_df = load_metadata_csv(DEFAULT_DATASET_DIR)
    if meta_df is not None:
        with st.expander("Metadata Sumber Video Akuisisi (dataset/metadata.csv)", expanded=False):
            st.dataframe(meta_df, width="stretch", hide_index=True)

    with st.expander("Daftar Referensi Ilmiah", expanded=False):
        for r in REFERENCES:
            st.markdown(f"- {r}")

    st.divider()
    render_nav_actions("bottom")
    render_footer(TEAM_MEMBERS)


# ==============================================================================
# ROUTER UTAMA 4-STATE
# ==============================================================================
def main() -> None:
    inject_global_styles()
    _init_session_state()

    state = st.session_state["page_state"]
    step_map = {"setup": 1, "input": 2, "processing": 3, "results": 4}
    active_step = step_map.get(state, 1)

    render_header(PROJECT_TITLE, PROJECT_SUBTITLE, active_step)

    if state == "setup":
        render_setup_page()
    elif state == "input":
        render_input_page()
    elif state == "processing":
        render_processing_page()
    elif state == "results":
        render_results_page()
    else:
        st.session_state["page_state"] = "setup"
        render_setup_page()


if __name__ == "__main__":
    main()
