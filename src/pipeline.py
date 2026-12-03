"""Orkestrator 6 tahap pipeline pengolahan citra digital dengan progress callback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable
import numpy as np
import pandas as pd

from src.config import CATEGORIES, STAGE_NAMES, PipelineConfig
from src.evaluation import (
    compare_feature_schemes,
    compute_category_summary,
    compute_feature_separability,
    compute_pca_2d,
    run_error_analysis,
)
from src.features_color import extract_color_features, get_color_feature_names
from src.features_texture import GLCM_FEATURE_NAMES, extract_glcm_features
from src.io_loader import ImageSample
from src.preprocessing import adaptive_resize, apply_median_filter
from src.roi import create_circular_roi_mask, render_roi_overlay, segment_otsu_morphology


@dataclass
class PipelineEvent:
    """Event pemantau proses real-time yang dipancarkan setiap tahap pipeline."""

    stage_index: int
    stage_name: str
    progress: float
    status: str  # "running" | "done" | "warning"
    message: str
    elapsed_ms: float = 0.0
    preview_images: dict[str, np.ndarray] | None = None


@dataclass
class SampleArtifact:
    """Seluruh artefak visual dan numerik untuk satu sampel gambar."""

    sample: ImageSample
    resized_rgb: np.ndarray
    interp_method: str
    median_rgb: np.ndarray
    circular_mask: np.ndarray
    circular_overlay_rgb: np.ndarray
    roi_pixel_ratio: float
    otsu_mask: np.ndarray
    otsu_overlay_rgb: np.ndarray
    otsu_threshold: float
    gray_quant_vis: np.ndarray
    histograms: dict
    features: dict[str, float]


@dataclass
class PipelineResult:
    """Hasil lengkap eksekusi 6 tahap pipeline untuk seluruh sampel."""

    config: PipelineConfig
    artifacts: list[SampleArtifact]
    samples_meta_df: pd.DataFrame
    features_df: pd.DataFrame
    summary_df: pd.DataFrame
    separability_df: pd.DataFrame
    method_comparison_df: pd.DataFrame
    pca_color_df: pd.DataFrame
    pca_color_var: tuple[float, float]
    pca_combined_df: pd.DataFrame
    pca_combined_var: tuple[float, float]
    error_analysis: dict
    logs: list[str]
    total_elapsed_ms: float


ProgressCallback = Callable[[PipelineEvent], None]


def _emit(
    callback: ProgressCallback | None,
    logs: list[str],
    stage_index: int,
    progress: float,
    status: str,
    message: str,
    elapsed_ms: float = 0.0,
    preview_images: dict[str, np.ndarray] | None = None,
) -> None:
    stage_name = STAGE_NAMES[stage_index - 1]
    logs.append(f"[{stage_name}] {message}")
    if callback is not None:
        callback(
            PipelineEvent(
                stage_index=stage_index,
                stage_name=stage_name,
                progress=float(np.clip(progress, 0.0, 1.0)),
                status=status,
                message=message,
                elapsed_ms=elapsed_ms,
                preview_images=preview_images,
            )
        )


def _pick_representative_artifacts(artifacts: list[SampleArtifact]) -> dict[str, SampleArtifact]:
    """Memilih 1 sampel representatif per kategori (prioritas pertama) untuk live preview."""
    picked: dict[str, SampleArtifact] = {}
    for cat in CATEGORIES:
        for art in artifacts:
            if art.sample.category == cat:
                picked[cat] = art
                break
    return picked


def save_outputs_csv(result: PipelineResult, output_dir: str | Path) -> dict[str, Path]:
    """Menyimpan 3 file CSV hasil analisis ke folder outputs/."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    p_features = out_path / "features_all_samples.csv"
    p_summary = out_path / "summary_by_category.csv"
    p_comp = out_path / "method_comparison.csv"

    result.features_df.to_csv(p_features, index=False, encoding="utf-8")
    result.summary_df.to_csv(p_summary, index=False, encoding="utf-8")
    result.method_comparison_df.to_csv(p_comp, index=False, encoding="utf-8")
    return {
        "features_all_samples": p_features,
        "summary_by_category": p_summary,
        "method_comparison": p_comp,
    }


def run_pipeline(
    samples: list[ImageSample],
    config: PipelineConfig,
    on_progress: ProgressCallback | None = None,
    output_dir: str | Path | None = None,
) -> PipelineResult:
    """Menjalankan 6 tahap pipeline pengolahan citra digital secara berurutan."""
    if not samples:
        raise ValueError("Daftar sampel citra kosong.")

    t_start_all = time.perf_counter()
    logs: list[str] = []

    # ------------------------------------------------------------------
    # TAHAP 1: AKUISISI & QC CITRA
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(on_progress, logs, 1, 0.05, "running", f"Memeriksa {len(samples)} sampel citra input...")
    meta_rows: list[dict] = []
    for s in samples:
        meta_rows.append(
            {
                "sample_id": s.sample_id,
                "filename": s.filename,
                "category": s.category,
                "orig_width": s.orig_width,
                "orig_height": s.orig_height,
                "orig_mode": s.orig_mode,
                "upscaled_flag": s.upscaled_flag,
                "aspect_warning": s.aspect_warning,
                "source_type": s.source_type,
            }
        )
        qc_notes: list[str] = []
        if s.orig_mode != "RGB":
            qc_notes.append(f"konversi {s.orig_mode}->RGB")
        if s.upscaled_flag:
            qc_notes.append(f"resolusi kecil ({s.orig_width}x{s.orig_height} -> akan di-upscale)")
        note_str = f" [{', '.join(qc_notes)}]" if qc_notes else " [OK]"
        _emit(
            on_progress,
            logs,
            1,
            0.10,
            "running",
            f"Tervalidasi {s.sample_id} ({s.category}): {s.filename} ({s.orig_width}×{s.orig_height} px){note_str}",
        )

    samples_meta_df = pd.DataFrame(meta_rows)
    counts_by_cat = {c: int((samples_meta_df["category"] == c).sum()) for c in CATEGORIES}
    t1_ms = (time.perf_counter() - t0) * 1000.0
    _emit(
        on_progress,
        logs,
        1,
        0.16,
        "done",
        f"Akuisisi selesai: Undercooked={counts_by_cat['undercooked']}, Cooked={counts_by_cat['cooked']}, Overcooked={counts_by_cat['overcooked']}.",
        elapsed_ms=t1_ms,
    )
    if config.demo_delay_sec > 0:
        time.sleep(config.demo_delay_sec)

    # ------------------------------------------------------------------
    # TAHAP 2: PREPROCESSING (ADAPTIVE RESIZE & MEDIAN FILTER)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(
        on_progress,
        logs,
        2,
        0.20,
        "running",
        f"Menyamakan resolusi ke {config.target_size}×{config.target_size} px dan menerapkan Median Filter ({config.median_kernel}×{config.median_kernel})...",
    )
    preprocessed_data: list[tuple[ImageSample, np.ndarray, str, np.ndarray]] = []
    preview_stage2: dict[str, np.ndarray] = {}

    for idx, s in enumerate(samples):
        resized, interp = adaptive_resize(s.rgb_original, size=config.target_size)
        median_rgb = apply_median_filter(resized, kernel_size=config.median_kernel)
        preprocessed_data.append((s, resized, interp, median_rgb))
        if s.category not in preview_stage2:
            preview_stage2[f"Median ({s.category})"] = median_rgb
        _emit(
            on_progress,
            logs,
            2,
            0.20 + 0.12 * ((idx + 1) / len(samples)),
            "running",
            f"{s.sample_id}: {s.orig_width}×{s.orig_height} → {config.target_size}×{config.target_size} ({interp}), Median {config.median_kernel}×{config.median_kernel}.",
        )

    t2_ms = (time.perf_counter() - t0) * 1000.0
    _emit(
        on_progress,
        logs,
        2,
        0.34,
        "done",
        f"Preprocessing selesai untuk {len(samples)} gambar.",
        elapsed_ms=t2_ms,
        preview_images=preview_stage2,
    )
    if config.demo_delay_sec > 0:
        time.sleep(config.demo_delay_sec)

    # ------------------------------------------------------------------
    # TAHAP 3: EKSTRAKSI ROI (CIRCULAR CENTER ROI + PEMBANDING OTSU)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(
        on_progress,
        logs,
        3,
        0.38,
        "running",
        f"Mengekstrak Circular Center ROI (radius={config.roi_radius_ratio:.2f}) & pembanding Otsu+Morfologi...",
    )
    roi_data: list[tuple] = []
    preview_stage3: dict[str, np.ndarray] = {}

    for idx, (s, resized, interp, median_rgb) in enumerate(preprocessed_data):
        circ_mask = create_circular_roi_mask(median_rgb.shape[:2], radius_ratio=config.roi_radius_ratio)
        circ_overlay = render_roi_overlay(median_rgb, circ_mask, contour_color=(0, 220, 120))
        roi_ratio = float(np.mean(circ_mask)) * 100.0

        otsu_mask, otsu_thresh = segment_otsu_morphology(median_rgb, morph_kernel=config.otsu_morph_kernel)
        otsu_overlay = render_roi_overlay(median_rgb, otsu_mask, contour_color=(255, 90, 90))

        roi_data.append(
            (s, resized, interp, median_rgb, circ_mask, circ_overlay, roi_ratio, otsu_mask, otsu_overlay, otsu_thresh)
        )
        if f"ROI ({s.category})" not in preview_stage3:
            preview_stage3[f"ROI ({s.category})"] = circ_overlay

        _emit(
            on_progress,
            logs,
            3,
            0.38 + 0.12 * ((idx + 1) / len(samples)),
            "running",
            f"{s.sample_id}: Piksel aktif Circular ROI = {roi_ratio:.1f}%, ambang pembanding Otsu = {otsu_thresh:.1f}.",
        )

    t3_ms = (time.perf_counter() - t0) * 1000.0
    _emit(
        on_progress,
        logs,
        3,
        0.52,
        "done",
        "Ekstraksi ROI selesai. Latar belakang sudut berhasil dieliminasi.",
        elapsed_ms=t3_ms,
        preview_images=preview_stage3,
    )
    if config.demo_delay_sec > 0:
        time.sleep(config.demo_delay_sec)

    # ------------------------------------------------------------------
    # TAHAP 4: EKSTRAKSI FITUR WARNA (CABANG A - BASELINE)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(
        on_progress,
        logs,
        4,
        0.56,
        "running",
        "Mengekstrak 36 fitur Color Moments pada ruang warna RGB, HSV, dan CIE Lab...",
    )
    color_results: list[tuple[dict[str, float], dict]] = []
    for idx, item in enumerate(roi_data):
        s, _, _, median_rgb, circ_mask, *_ = item
        c_feats, hists = extract_color_features(median_rgb, circ_mask)
        color_results.append((c_feats, hists))
        _emit(
            on_progress,
            logs,
            4,
            0.56 + 0.12 * ((idx + 1) / len(samples)),
            "running",
            f"{s.sample_id}: L* mean = {c_feats['Lab_L_mean']:.2f}, a* mean = {c_feats['Lab_a_mean']:.2f}, b* mean = {c_feats['Lab_b_mean']:.2f}.",
        )

    t4_ms = (time.perf_counter() - t0) * 1000.0
    _emit(on_progress, logs, 4, 0.70, "done", "Ekstraksi 36 fitur warna (RGB, HSV, CIE Lab) selesai.", elapsed_ms=t4_ms)
    if config.demo_delay_sec > 0:
        time.sleep(config.demo_delay_sec)

    # ------------------------------------------------------------------
    # TAHAP 5: EKSTRAKSI TEKSTUR HARALICK GLCM (CABANG B - PEMBANDING)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(
        on_progress,
        logs,
        5,
        0.74,
        "running",
        f"Menghitung Masked Haralick GLCM ({config.glcm_levels} level, jarak d={config.glcm_distance}, 4 sudut)...",
    )
    artifacts: list[SampleArtifact] = []
    feature_rows: list[dict] = []

    for idx, (item, (c_feats, hists)) in enumerate(zip(roi_data, color_results)):
        s, resized, interp, median_rgb, circ_mask, circ_overlay, roi_ratio, otsu_mask, otsu_overlay, otsu_thresh = item
        t_feats, gray_q_vis = extract_glcm_features(
            median_rgb,
            circ_mask,
            levels=config.glcm_levels,
            distance=config.glcm_distance,
        )
        merged_feats = {**c_feats, **t_feats}
        artifacts.append(
            SampleArtifact(
                sample=s,
                resized_rgb=resized,
                interp_method=interp,
                median_rgb=median_rgb,
                circular_mask=circ_mask,
                circular_overlay_rgb=circ_overlay,
                roi_pixel_ratio=roi_ratio,
                otsu_mask=otsu_mask,
                otsu_overlay_rgb=otsu_overlay,
                otsu_threshold=otsu_thresh,
                gray_quant_vis=gray_q_vis,
                histograms=hists,
                features=merged_feats,
            )
        )
        feature_rows.append(
            {
                "sample_id": s.sample_id,
                "filename": s.filename,
                "category": s.category,
                **merged_feats,
            }
        )
        _emit(
            on_progress,
            logs,
            5,
            0.74 + 0.12 * ((idx + 1) / len(samples)),
            "running",
            f"{s.sample_id}: GLCM Contrast={t_feats['GLCM_contrast']:.2f}, Homogeneity={t_feats['GLCM_homogeneity']:.3f}, Entropy={t_feats['GLCM_entropy']:.2f}.",
        )

    t5_ms = (time.perf_counter() - t0) * 1000.0
    _emit(on_progress, logs, 5, 0.88, "done", "Ekstraksi 5 parameter tekstur Haralick GLCM selesai.", elapsed_ms=t5_ms)
    if config.demo_delay_sec > 0:
        time.sleep(config.demo_delay_sec)

    # ------------------------------------------------------------------
    # TAHAP 6: EVALUASI SEPARABILITAS, PERBANDINGAN METODE & ERROR ANALYSIS
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    _emit(on_progress, logs, 6, 0.91, "running", "Menghitung statistik kategori, Fisher Discriminant Ratio, PCA 2D, & Error Analysis...")
    features_df = pd.DataFrame(feature_rows)
    all_feature_cols = get_color_feature_names() + list(GLCM_FEATURE_NAMES)

    summary_df = compute_category_summary(features_df, all_feature_cols)
    separability_df = compute_feature_separability(features_df, all_feature_cols)
    method_comp_df = compare_feature_schemes(features_df)
    pca_color_df, pca_color_var = compute_pca_2d(features_df, get_color_feature_names("Lab"))
    pca_combined_df, pca_combined_var = compute_pca_2d(
        features_df, get_color_feature_names("Lab") + list(GLCM_FEATURE_NAMES)
    )
    err_analysis = run_error_analysis(features_df, samples_meta_df)

    total_ms = (time.perf_counter() - t_start_all) * 1000.0
    t6_ms = (time.perf_counter() - t0) * 1000.0
    _emit(
        on_progress,
        logs,
        6,
        1.0,
        "done",
        f"Seluruh 6 tahap pipeline selesai dalam {total_ms:.0f} ms.",
        elapsed_ms=t6_ms,
    )

    result = PipelineResult(
        config=config,
        artifacts=artifacts,
        samples_meta_df=samples_meta_df,
        features_df=features_df,
        summary_df=summary_df,
        separability_df=separability_df,
        method_comparison_df=method_comp_df,
        pca_color_df=pca_color_df,
        pca_color_var=pca_color_var,
        pca_combined_df=pca_combined_df,
        pca_combined_var=pca_combined_var,
        error_analysis=err_analysis,
        logs=logs,
        total_elapsed_ms=total_ms,
    )

    if config.auto_save_csv and output_dir is not None:
        save_outputs_csv(result, output_dir)

    return result
