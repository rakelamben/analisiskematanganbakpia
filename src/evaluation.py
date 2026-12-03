"""Tahap 6 Pipeline: Evaluasi separabilitas fitur, perbandingan metode, PCA 2D, dan Error Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CATEGORIES
from src.features_color import get_color_feature_names
from src.features_texture import GLCM_FEATURE_NAMES


def get_method_schemes() -> dict[str, list[str]]:
    """Definisi 5 skema fitur yang dibandingkan pada evaluasi multivariat."""
    return {
        "RGB Saja (Baseline Awal)": get_color_feature_names("RGB"),
        "HSV Saja": get_color_feature_names("HSV"),
        "CIE Lab Saja (Warna Terbaik)": get_color_feature_names("Lab"),
        "GLCM Saja (Tekstur)": list(GLCM_FEATURE_NAMES),
        "CIE Lab + GLCM (Warna + Tekstur)": get_color_feature_names("Lab") + list(GLCM_FEATURE_NAMES),
    }


def _standardize_matrix(x: np.ndarray) -> np.ndarray:
    """Standardisasi Z-Score per kolom dengan pengaman kolom konstan."""
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std_safe = np.where(std < 1e-12, 1.0, std)
    return (x - mean) / std_safe


def _pairwise_euclidean(x: np.ndarray) -> np.ndarray:
    diff = x[:, None, :] - x[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def compute_category_summary(features_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Menghitung statistik Mean, Std, Min, dan Max per kategori untuk setiap fitur."""
    rows: list[dict] = []
    for cat in CATEGORIES:
        sub = features_df[features_df["category"] == cat]
        if sub.empty:
            continue
        for col in feature_cols:
            vals = sub[col].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "category": cat,
                    "feature": col,
                    "n": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            )
    return pd.DataFrame(rows)


def compute_feature_separability(features_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Menghitung Fisher Discriminant Ratio (FDR) tiap fitur untuk merangking daya pisah antar kategori."""
    rows: list[dict] = []
    cats_present = [c for c in CATEGORIES if (features_df["category"] == c).any()]

    for col in feature_cols:
        vals_all = features_df[col].to_numpy(dtype=np.float64)
        global_mean = float(np.mean(vals_all))
        n_total = len(vals_all)

        between_ss = 0.0
        within_ss = 0.0
        for cat in cats_present:
            g = features_df.loc[features_df["category"] == cat, col].to_numpy(dtype=np.float64)
            between_ss += len(g) * ((float(np.mean(g)) - global_mean) ** 2)
            within_ss += float(np.sum((g - float(np.mean(g))) ** 2))

        k = max(len(cats_present), 1)
        between_var = between_ss / max(k - 1, 1)
        within_var = within_ss / max(n_total - k, 1) if n_total > k else (within_ss / max(n_total, 1))
        fdr = between_var / (within_var + 1e-9)

        if col.startswith("RGB_"):
            group = "RGB"
        elif col.startswith("HSV_"):
            group = "HSV"
        elif col.startswith("Lab_"):
            group = "CIE Lab"
        elif col.startswith("GLCM_"):
            group = "GLCM"
        else:
            group = "Lainnya"

        rows.append(
            {
                "feature": col,
                "group": group,
                "fdr": float(fdr),
                "between_var": float(between_var),
                "within_var": float(within_var),
            }
        )

    df_sep = pd.DataFrame(rows).sort_values("fdr", ascending=False).reset_index(drop=True)
    df_sep["rank"] = np.arange(1, len(df_sep) + 1)
    return df_sep[["rank", "feature", "group", "fdr", "between_var", "within_var"]]


def _compute_cluster_metrics(x_std: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Menghitung Silhouette Score, Davies-Bouldin Index, dan Inter/Intra Distance Ratio."""
    unique_cats = [c for c in CATEGORIES if np.any(labels == c)]
    counts = [int(np.sum(labels == c)) for c in unique_cats]
    can_cluster_metrics = len(unique_cats) >= 2 and all(c >= 2 for c in counts)

    centroids = {c: np.mean(x_std[labels == c], axis=0) for c in unique_cats}

    # Inter-class distance (rata-rata jarak antar pasangan centroid kategori)
    inter_dists: list[float] = []
    for i in range(len(unique_cats)):
        for j in range(i + 1, len(unique_cats)):
            d = float(np.linalg.norm(centroids[unique_cats[i]] - centroids[unique_cats[j]]))
            inter_dists.append(d)
    inter_class_dist = float(np.mean(inter_dists)) if inter_dists else 0.0

    # Intra-class distance (rata-rata jarak sampel ke centroid kategorinya sendiri)
    intra_dists: list[float] = []
    scatter_per_cat: dict[str, float] = {}
    for c in unique_cats:
        pts = x_std[labels == c]
        d_to_c = np.linalg.norm(pts - centroids[c], axis=1)
        intra_dists.extend(d_to_c.tolist())
        scatter_per_cat[c] = float(np.mean(d_to_c))
    intra_class_dist = float(np.mean(intra_dists)) if intra_dists else 0.0

    inter_intra_ratio = (
        inter_class_dist / (intra_class_dist + 1e-9) if intra_class_dist > 1e-9 else float(inter_class_dist)
    )

    if not can_cluster_metrics:
        return {
            "silhouette_score": float("nan"),
            "davies_bouldin_index": float("nan"),
            "inter_class_dist": inter_class_dist,
            "intra_class_dist": intra_class_dist,
            "inter_intra_ratio": inter_intra_ratio,
        }

    # Silhouette Score manual (pure numpy)
    dist_mat = _pairwise_euclidean(x_std)
    sil_scores: list[float] = []
    for idx in range(len(x_std)):
        own_c = labels[idx]
        own_mask = labels == own_c
        own_indices = np.where(own_mask)[0]
        other_own = own_indices[own_indices != idx]
        a_i = float(np.mean(dist_mat[idx, other_own])) if len(other_own) > 0 else 0.0

        b_candidates: list[float] = []
        for c in unique_cats:
            if c == own_c:
                continue
            b_candidates.append(float(np.mean(dist_mat[idx, labels == c])))
        b_i = min(b_candidates) if b_candidates else 0.0
        denom = max(a_i, b_i)
        sil_scores.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    silhouette = float(np.mean(sil_scores))

    # Davies-Bouldin Index (DBI)
    db_terms: list[float] = []
    for i, c_i in enumerate(unique_cats):
        max_r = 0.0
        for j, c_j in enumerate(unique_cats):
            if i == j:
                continue
            m_ij = float(np.linalg.norm(centroids[c_i] - centroids[c_j]))
            r_ij = (scatter_per_cat[c_i] + scatter_per_cat[c_j]) / max(m_ij, 1e-9)
            if r_ij > max_r:
                max_r = r_ij
        db_terms.append(max_r)
    dbi = float(np.mean(db_terms))

    return {
        "silhouette_score": silhouette,
        "davies_bouldin_index": dbi,
        "inter_class_dist": inter_class_dist,
        "intra_class_dist": intra_class_dist,
        "inter_intra_ratio": inter_intra_ratio,
    }


def compare_feature_schemes(features_df: pd.DataFrame) -> pd.DataFrame:
    """Membandingkan 5 skema fitur (Baseline Warna vs Warna + Tekstur GLCM)."""
    schemes = get_method_schemes()
    labels = features_df["category"].to_numpy()
    rows: list[dict] = []

    for scheme_name, cols in schemes.items():
        x_raw = features_df[cols].to_numpy(dtype=np.float64)
        x_std = _standardize_matrix(x_raw)
        metrics = _compute_cluster_metrics(x_std, labels)
        rows.append(
            {
                "skema": scheme_name,
                "jumlah_fitur": len(cols),
                **metrics,
            }
        )

    return pd.DataFrame(rows)


def compute_pca_2d(
    features_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Menghitung proyeksi PCA 2D menggunakan SVD setelah standardisasi Z-Score."""
    x_raw = features_df[feature_cols].to_numpy(dtype=np.float64)
    x_std = _standardize_matrix(x_raw)
    x_centered = x_std - np.mean(x_std, axis=0)

    if x_centered.shape[0] < 2:
        pca_df = features_df[["sample_id", "filename", "category"]].copy()
        pca_df["PC1"] = 0.0
        pca_df["PC2"] = 0.0
        return pca_df, (0.0, 0.0)

    _, s, vt = np.linalg.svd(x_centered, full_matrices=False)
    total_var = float(np.sum(s ** 2))
    var_ratios = (s ** 2) / total_var if total_var > 1e-12 else np.zeros_like(s)

    coords = x_centered @ vt[:2].T
    pc1 = coords[:, 0]
    pc2 = coords[:, 1] if coords.shape[1] > 1 else np.zeros(len(coords))
    v1 = float(var_ratios[0] * 100.0) if len(var_ratios) > 0 else 0.0
    v2 = float(var_ratios[1] * 100.0) if len(var_ratios) > 1 else 0.0

    pca_df = features_df[["sample_id", "filename", "category"]].copy().reset_index(drop=True)
    pca_df["PC1"] = pc1
    pca_df["PC2"] = pc2
    return pca_df, (v1, v2)


def run_error_analysis(features_df: pd.DataFrame, samples_meta: pd.DataFrame) -> dict:
    """Mendeteksi keterbatasan data: upscaling, potensi duplikat, dan sampel borderline."""
    combined_cols = get_color_feature_names("Lab") + list(GLCM_FEATURE_NAMES)
    x_std = _standardize_matrix(features_df[combined_cols].to_numpy(dtype=np.float64))
    labels = features_df["category"].to_numpy()
    sample_ids = features_df["sample_id"].tolist()
    filenames = features_df["filename"].tolist()

    # 1. Sampel upscaled atau rasio aspek menyimpang
    upscaled_df = samples_meta[samples_meta["upscaled_flag"] == True].copy()  # noqa: E712

    # 2. Deteksi pasangan sangat mirip dalam kategori yang sama (potensi duplikat / homogenitas tinggi)
    dist_mat = _pairwise_euclidean(x_std)
    n = len(sample_ids)
    # Normalisasi jarak terhadap akar jumlah dimensi agar threshold konsisten
    rms_dist = dist_mat / np.sqrt(max(x_std.shape[1], 1))
    duplicate_pairs: list[dict] = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j] and rms_dist[i, j] < 0.15:
                duplicate_pairs.append(
                    {
                        "sample_a": f"{sample_ids[i]} ({filenames[i]})",
                        "sample_b": f"{sample_ids[j]} ({filenames[j]})",
                        "category": labels[i],
                        "normalized_feature_distance": round(float(rms_dist[i, j]), 4),
                    }
                )

    # 3. Borderline / jarak ke centroid sendiri vs centroid kategori lain terdekat
    unique_cats = [c for c in CATEGORIES if np.any(labels == c)]
    centroids = {c: np.mean(x_std[labels == c], axis=0) for c in unique_cats}
    borderline_rows: list[dict] = []
    for i in range(n):
        own_c = labels[i]
        own_d = float(np.linalg.norm(x_std[i] - centroids[own_c]))
        other_dists = {
            c: float(np.linalg.norm(x_std[i] - centroids[c]))
            for c in unique_cats
            if c != own_c
        }
        if other_dists:
            nearest_other_cat = min(other_dists, key=other_dists.get)
            nearest_other_d = other_dists[nearest_other_cat]
            margin = nearest_other_d - own_d
        else:
            nearest_other_cat = "-"
            nearest_other_d = 0.0
            margin = 0.0

        borderline_rows.append(
            {
                "sample_id": sample_ids[i],
                "filename": filenames[i],
                "category": own_c,
                "dist_to_own_centroid": round(own_d, 3),
                "nearest_other_category": nearest_other_cat,
                "dist_to_other_centroid": round(nearest_other_d, 3),
                "separation_margin": round(margin, 3),
                "status": "Jelas Terpisah" if margin > 0.5 else ("Perlu Perhatian (Dekat Batas)" if margin >= 0 else "Tumpang Tindih ke Kategori Lain"),
            }
        )

    borderline_df = pd.DataFrame(borderline_rows).sort_values("separation_margin").reset_index(drop=True)

    return {
        "upscaled_samples": upscaled_df,
        "potential_duplicates": pd.DataFrame(duplicate_pairs),
        "borderline_analysis": borderline_df,
    }
