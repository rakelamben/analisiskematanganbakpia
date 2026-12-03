"""Tahap 2 Pipeline: Adaptive Resize dan Median Filter Denoising (Archandani, 2022)."""

from __future__ import annotations

import cv2
import numpy as np


def adaptive_resize(img_rgb: np.ndarray, size: int = 256) -> tuple[np.ndarray, str]:
    """Menyamakan resolusi citra ke size x size dengan interpolasi adaptif.

    - INTER_AREA digunakan saat memperkecil citra untuk mencegah aliasing.
    - INTER_CUBIC digunakan saat memperbesar citra kecil agar transisi tetap halus.
    """
    h, w = img_rgb.shape[:2]
    if h == size and w == size:
        return img_rgb.copy(), "NONE (Sudah sesuai)"

    if max(h, w) > size and min(h, w) >= size:
        interp = cv2.INTER_AREA
        method_name = "INTER_AREA (Downscale)"
    elif min(h, w) < size and max(h, w) <= size:
        interp = cv2.INTER_CUBIC
        method_name = "INTER_CUBIC (Upscale)"
    else:
        interp = cv2.INTER_AREA if (h * w) > (size * size) else cv2.INTER_CUBIC
        method_name = "INTER_AREA" if interp == cv2.INTER_AREA else "INTER_CUBIC"

    resized = cv2.resize(img_rgb, (size, size), interpolation=interp)
    return resized, method_name


def apply_median_filter(img_rgb: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Menerapkan Median Filter per kanal RGB untuk meredam noise tanpa mengaburkan tepi."""
    k = int(kernel_size)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    return cv2.medianBlur(img_rgb, k)
