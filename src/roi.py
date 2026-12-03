"""Tahap 3 Pipeline: Ekstraksi Circular Center ROI dan pembanding Otsu + Morfologi."""

from __future__ import annotations

import cv2
import numpy as np


def create_circular_roi_mask(shape_hw: tuple[int, int], radius_ratio: float = 0.65) -> np.ndarray:
    """Membuat masker biner lingkaran terpusat untuk membuang latar sudut dan fokus di browning zone."""
    h, w = shape_hw
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    radius = (float(radius_ratio) * min(h, w)) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
    return dist_sq <= (radius ** 2)


def segment_otsu_morphology(img_rgb: np.ndarray, morph_kernel: int = 5) -> tuple[np.ndarray, float]:
    """Segmentasi pembanding Otsu Thresholding + Morfologi Opening & Closing (Srivastava et al., 2014)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    thresh_val, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = max(3, int(morph_kernel) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    mask = closed > 0
    # Pertahankan komponen terbesar jika ada agar noise latar hilang
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = labels == largest_label

    return mask, float(thresh_val)


def render_roi_overlay(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    contour_color: tuple[int, int, int] = (0, 220, 120),
) -> np.ndarray:
    """Merender citra ROI dengan area luar diredupkan dan batas masker digambar kontur."""
    vis = img_rgb.astype(np.float32).copy()
    vis[~mask] *= 0.25
    out = np.clip(vis, 0, 255).astype(np.uint8)

    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, contour_color, thickness=2)
    return out
