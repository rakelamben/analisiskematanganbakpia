"""Unit tests otomatis untuk seluruh modul pipeline pengolahan citra bakpia pathok."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import CATEGORIES, DEFAULT_DATASET_DIR, PipelineConfig
from src.features_color import extract_color_features, get_color_feature_names
from src.features_texture import GLCM_FEATURE_NAMES, extract_glcm_features
from src.io_loader import load_dataset_folder
from src.pipeline import PipelineEvent, run_pipeline
from src.preprocessing import adaptive_resize, apply_median_filter
from src.roi import create_circular_roi_mask


def test_io_loader_dataset_loads_rgb_uint8():
    samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=256)
    assert len(samples) == 9
    cats = [s.category for s in samples]
    for c in CATEGORIES:
        assert cats.count(c) == 3
    for s in samples:
        assert s.rgb_original.ndim == 3
        assert s.rgb_original.shape[2] == 3
        assert s.rgb_original.dtype == np.uint8


def test_preprocessing_resize_and_median_no_nan():
    samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=256)
    for s in samples:
        resized, interp = adaptive_resize(s.rgb_original, size=256)
        assert resized.shape == (256, 256, 3)
        assert interp in {"NONE (Sudah sesuai)", "INTER_AREA (Downscale)", "INTER_CUBIC (Upscale)", "INTER_AREA", "INTER_CUBIC"}
        filtered = apply_median_filter(resized, kernel_size=3)
        assert filtered.shape == (256, 256, 3)
        assert not np.isnan(filtered).any()


def test_circular_roi_mask_corners_false_center_true():
    mask = create_circular_roi_mask((256, 256), radius_ratio=0.65)
    assert mask.dtype == bool
    assert mask[128, 128] is np.True_
    for corner in ((0, 0), (0, 255), (255, 0), (255, 255)):
        assert mask[corner] is np.False_


def test_color_features_valid_ranges():
    samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=256)
    mask = create_circular_roi_mask((256, 256), radius_ratio=0.65)
    resized, _ = adaptive_resize(samples[0].rgb_original, size=256)
    filtered = apply_median_filter(resized, kernel_size=3)
    feats, hists = extract_color_features(filtered, mask)

    expected_cols = get_color_feature_names()
    assert len(expected_cols) == 36
    for col in expected_cols:
        assert col in feats
        assert np.isfinite(feats[col])
    assert 0.0 <= feats["Lab_L_mean"] <= 100.0
    assert set(hists.keys()) == {"RGB", "HSV", "Lab"}


def test_masked_glcm_invariant_to_outside_pixels():
    rng = np.random.default_rng(42)
    base_img = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    mask = create_circular_roi_mask((128, 128), radius_ratio=0.65)

    img_black_bg = base_img.copy()
    img_black_bg[~mask] = 0

    img_white_bg = base_img.copy()
    img_white_bg[~mask] = 255

    feats_black, _ = extract_glcm_features(img_black_bg, mask, levels=64, distance=1)
    feats_white, _ = extract_glcm_features(img_white_bg, mask, levels=64, distance=1)

    for k in GLCM_FEATURE_NAMES:
        assert np.isclose(feats_black[k], feats_white[k], atol=1e-12)


def test_full_pipeline_callback_and_physical_trend():
    samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=256)
    events: list[PipelineEvent] = []
    cfg = PipelineConfig(auto_save_csv=False)
    res = run_pipeline(samples, cfg, on_progress=events.append)

    assert len(events) > 6
    assert events[-1].progress == pytest.approx(1.0)
    stages_seen = [e.stage_index for e in events]
    assert set(stages_seen) == {1, 2, 3, 4, 5, 6}
    assert len(res.method_comparison_df) == 5

    means = res.features_df.groupby("category")["Lab_L_mean"].mean()
    assert means["undercooked"] > means["cooked"] > means["overcooked"]


def test_pipeline_minimal_one_per_category_fallback():
    all_samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=256)
    minimal = []
    for cat in CATEGORIES:
        minimal.append(next(s for s in all_samples if s.category == cat))

    cfg = PipelineConfig(auto_save_csv=False)
    res = run_pipeline(minimal, cfg)
    assert len(res.features_df) == 3
    assert len(res.method_comparison_df) == 5
    # Silhouette NaN pada N=1 per kategori, namun inter_class_dist tetap valid
    assert np.all(np.isfinite(res.method_comparison_df["inter_class_dist"]))
