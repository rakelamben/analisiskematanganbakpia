"""Tahap 5 Pipeline (Cabang B - Pembanding): Ekstraksi tekstur Masked Haralick GLCM."""

from __future__ import annotations

import cv2
import numpy as np

GLCM_FEATURE_NAMES = [
    "GLCM_contrast",
    "GLCM_homogeneity",
    "GLCM_energy",
    "GLCM_correlation",
    "GLCM_entropy",
]

ANGLE_OFFSETS: dict[str, tuple[int, int]] = {
    "0": (0, 1),
    "45": (-1, 1),
    "90": (-1, 0),
    "135": (-1, -1),
}


def quantize_grayscale(img_rgb: np.ndarray, levels: int = 64) -> np.ndarray:
    """Mengonversi RGB ke grayscale lalu mengkuantisasi ke [0, levels - 1]."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    q = np.floor(gray.astype(np.float64) * (levels / 256.0)).astype(np.int32)
    return np.clip(q, 0, levels - 1)


def compute_masked_glcm(
    gray_quant: np.ndarray,
    mask: np.ndarray,
    levels: int = 64,
    distance: int = 1,
) -> np.ndarray:
    """Membangun matriks GLCM simetris dan ter-normalisasi untuk 4 sudut hanya di dalam mask.

    Hanya pasangan piksel bertetangga (p1, p2) yang KEDUANYA berada di dalam mask == True
    yang dihitung, sehingga piksel 0 di luar lingkaran ROI tidak menimbulkan bias tekstur.
    Returns array berbentuk (4, levels, levels) untuk sudut [0°, 45°, 90°, 135°].
    """
    h, w = gray_quant.shape
    d = max(1, int(distance))
    matrices = np.zeros((4, levels, levels), dtype=np.float64)

    for idx, (_, (dy_unit, dx_unit)) in enumerate(ANGLE_OFFSETS.items()):
        dy, dx = dy_unit * d, dx_unit * d

        r1_start = max(0, -dy)
        r1_end = min(h, h - dy)
        c1_start = max(0, -dx)
        c1_end = min(w, w - dx)

        r2_start = r1_start + dy
        r2_end = r1_end + dy
        c2_start = c1_start + dx
        c2_end = c1_end + dx

        if r1_end <= r1_start or c1_end <= c1_start:
            continue

        m1 = mask[r1_start:r1_end, c1_start:c1_end]
        m2 = mask[r2_start:r2_end, c2_start:c2_end]
        valid = m1 & m2
        if not np.any(valid):
            continue

        p1 = gray_quant[r1_start:r1_end, c1_start:c1_end][valid]
        p2 = gray_quant[r2_start:r2_end, c2_start:c2_end][valid]

        flat_idx = p1 * levels + p2
        cooc = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = cooc + cooc.T
        total = float(sym.sum())
        if total > 0:
            sym /= total
        matrices[idx] = sym

    return matrices


def _haralick_props_from_matrix(p_mat: np.ndarray) -> dict[str, float]:
    """Menghitung 5 parameter Haralick dari satu matriks probabilitas GLCM simetris."""
    levels = p_mat.shape[0]
    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = i_idx - j_idx

    contrast = float(np.sum((diff ** 2) * p_mat))
    homogeneity = float(np.sum(p_mat / (1.0 + (diff ** 2))))
    asm = float(np.sum(p_mat ** 2))
    energy = float(np.sqrt(asm))

    mu_i = float(np.sum(i_idx * p_mat))
    mu_j = float(np.sum(j_idx * p_mat))
    sigma_i = float(np.sqrt(np.sum(((i_idx - mu_i) ** 2) * p_mat)))
    sigma_j = float(np.sqrt(np.sum(((j_idx - mu_j) ** 2) * p_mat)))
    if sigma_i * sigma_j > 1e-12:
        correlation = float(np.sum(((i_idx - mu_i) * (j_idx - mu_j) * p_mat)) / (sigma_i * sigma_j))
    else:
        correlation = 1.0

    nz = p_mat[p_mat > 0]
    entropy = float(-np.sum(nz * np.log2(nz))) if nz.size > 0 else 0.0

    return {
        "GLCM_contrast": contrast,
        "GLCM_homogeneity": homogeneity,
        "GLCM_energy": energy,
        "GLCM_correlation": correlation,
        "GLCM_entropy": entropy,
    }


def extract_glcm_features(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    levels: int = 64,
    distance: int = 1,
) -> tuple[dict[str, float], np.ndarray]:
    """Mengekstrak rata-rata 4 sudut untuk 5 parameter Haralick GLCM serta citra grayscale ROI."""
    gray_q = quantize_grayscale(img_rgb, levels=levels)
    glcm_4 = compute_masked_glcm(gray_q, mask=mask, levels=levels, distance=distance)

    per_angle = [_haralick_props_from_matrix(glcm_4[a]) for a in range(4)]
    averaged: dict[str, float] = {}
    for name in GLCM_FEATURE_NAMES:
        averaged[name] = float(np.mean([d[name] for d in per_angle]))

    # Citra grayscale terkuantisasi untuk visualisasi (skala 0-255, luar ROI digelapkan)
    gray_vis = np.zeros_like(gray_q, dtype=np.uint8)
    scale = 255.0 / max(levels - 1, 1)
    gray_vis[mask] = np.clip(np.round(gray_q[mask] * scale), 0, 255).astype(np.uint8)

    return averaged, gray_vis
