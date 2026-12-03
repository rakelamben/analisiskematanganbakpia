"""Tahap 4 Pipeline (Cabang A - Baseline): Ekstraksi fitur warna RGB, HSV, dan CIE Lab."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import rgb2lab

COLOR_SPACES: dict[str, dict] = {
    "RGB": {
        "channels": ("R", "G", "B"),
        "ranges": ((0.0, 255.0), (0.0, 255.0), (0.0, 255.0)),
    },
    "HSV": {
        "channels": ("H", "S", "V"),
        "ranges": ((0.0, 180.0), (0.0, 255.0), (0.0, 255.0)),
    },
    "Lab": {
        "channels": ("L", "a", "b"),
        "ranges": ((0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)),
    },
}

MOMENT_NAMES = ("mean", "std", "skew", "kurt")


def get_color_feature_names(space: str | None = None) -> list[str]:
    """Mengembalikan daftar nama kolom fitur warna untuk satu atau seluruh ruang warna."""
    spaces = [space] if space else list(COLOR_SPACES.keys())
    cols: list[str] = []
    for sp in spaces:
        for ch in COLOR_SPACES[sp]["channels"]:
            for m in MOMENT_NAMES:
                cols.append(f"{sp}_{ch}_{m}")
    return cols


def _compute_moments(values: np.ndarray) -> tuple[float, float, float, float]:
    """Menghitung Mean, Std, Skewness, dan Kurtosis secara aman terhadap variansi nol."""
    arr = values.astype(np.float64)
    mean_val = float(np.mean(arr))
    centered = arr - mean_val
    var_val = float(np.mean(centered ** 2))
    std_val = float(np.sqrt(var_val))
    if std_val < 1e-8:
        return mean_val, 0.0, 0.0, 0.0
    skew_val = float(np.mean(centered ** 3) / (std_val ** 3))
    kurt_val = float(np.mean(centered ** 4) / (var_val ** 2))
    return mean_val, std_val, skew_val, kurt_val


def convert_color_spaces(img_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Mengonversi citra RGB uint8 ke RGB, HSV (OpenCV), dan CIE Lab skala fisik."""
    rgb_f = img_rgb.astype(np.float64)
    hsv_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
    lab_f = rgb2lab(img_rgb)  # L* in [0, 100], a*/b* in [-128, 127]
    return {
        "RGB": rgb_f,
        "HSV": hsv_f,
        "Lab": lab_f,
    }


def extract_color_features(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    hist_bins: int = 32,
) -> tuple[dict[str, float], dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Mengekstrak 36 fitur Color Moments (3 ruang warna x 3 kanal x 4 momen) dan histogram ROI."""
    if not np.any(mask):
        raise ValueError("Masker ROI kosong; tidak ada piksel yang dapat diekstrak.")

    converted = convert_color_spaces(img_rgb)
    features: dict[str, float] = {}
    histograms: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for sp_name, sp_meta in COLOR_SPACES.items():
        img_sp = converted[sp_name]
        histograms[sp_name] = {}
        for ch_idx, ch_name in enumerate(sp_meta["channels"]):
            pixels = img_sp[:, :, ch_idx][mask]
            mean_v, std_v, skew_v, kurt_v = _compute_moments(pixels)
            features[f"{sp_name}_{ch_name}_mean"] = mean_v
            features[f"{sp_name}_{ch_name}_std"] = std_v
            features[f"{sp_name}_{ch_name}_skew"] = skew_v
            features[f"{sp_name}_{ch_name}_kurt"] = kurt_v

            rng = sp_meta["ranges"][ch_idx]
            counts, edges = np.histogram(pixels, bins=hist_bins, range=rng)
            norm_counts = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
            centers = 0.5 * (edges[:-1] + edges[1:])
            histograms[sp_name][ch_name] = {
                "centers": centers,
                "counts": norm_counts,
            }

    return features, histograms
