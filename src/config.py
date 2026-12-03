"""Konfigurasi global dan parameter default pipeline penelitian."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

PROJECT_TITLE = "Analisis Karakteristik Warna dan Tekstur Citra Digital untuk Identifikasi Tingkat Kematangan Produk Bakpia Pathok"
PROJECT_SUBTITLE = (
    "Studi Kasus: Produsen Rumahan Doyan Bakpia (Sleman, Yogyakarta) | "
    "Referensi Utama: Archandani (2022)"
)

TEAM_MEMBERS = [
    {"nama": "Eurecsan Dewantoro Putro", "nim": "24051130026"},
    {"nama": "Tsabitah Sarah", "nim": "24051130031"},
]

CATEGORIES = ["undercooked", "cooked", "overcooked"]

CATEGORY_LABELS = {
    "undercooked": "Undercooked (Kurang Matang)",
    "cooked": "Cooked (Matang Optimal)",
    "overcooked": "Overcooked (Terlalu Matang / Gosong)",
}

CATEGORY_SHORT_LABELS = {
    "undercooked": "Undercooked",
    "cooked": "Cooked",
    "overcooked": "Overcooked",
}

CATEGORY_COLORS = {
    "undercooked": "#E6B800",
    "cooked": "#C67C2E",
    "overcooked": "#5C2A14",
}

STAGE_NAMES = [
    "1. Akuisisi & QC Citra",
    "2. Preprocessing (Resize & Median)",
    "3. Ekstraksi ROI",
    "4. Ekstraksi Fitur Warna",
    "5. Ekstraksi Tekstur GLCM",
    "6. Evaluasi & Error Analysis",
]

GLCM_ANGLE_LABELS = ("0°", "45°", "90°", "135°")
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropy")

REFERENCES = [
    "Archandani, R. B. (2022). Introducing an Automatic Bread Quality Assessment Algorithm using Image Processing Technique. EJECE, 6(6), 31–38. [Paper Utama]",
    "Olakanmi, S. J., Jayas, D. S., & Paliwal, J. (2023). Applications of imaging systems for the assessment of quality characteristics of bread and other baked goods: A review. Comprehensive Reviews in Food Science and Food Safety, 22(3), 1817–1838.",
    "Srivastava, S., Boyat, S., & Sadistap, S. (2014). A Robust Machine Vision Algorithm Development for Quality Parameters Extraction of Circular Biscuits and Cookies Digital Images. Journal of Food Processing, 2014, 376360.",
    "Leiva-Valenzuela, G. A., Quilaqueo, M., Lagos, D., Estay, D., & Pedreschi, F. (2018). Effect of formulation and baking conditions on the structure and development of non-enzymatic browning in biscuit models using images. J. Food Sci. Technol., 55(4), 1234–1243.",
    "Mannaro, K., Baire, M., & Fanti, A. (2026). Interpretable Machine Learning for Multi-Dimensional Visual Quality Grading Under Small-Data Conditions: A Case Study on Artisanal Flatbread. MAKE, 8(7), 195.",
    "Pratama, R. A., Anggraeni, R., & Nanda, L. P. (2025). Analisis Pengendalian Kualitas Produk Bakpia Jogkem Alun-Alun Kidul Yogyakarta. Jurnal Pertanian Agros, 27(4), 382–391.",
    "Santosa, R. F., Irianto, H., & Khomah, I. (2022). Analisis Pengendalian Kualitas Produk dengan Metode Statistical Processing Control pada Usaha Bakpia Wirda. AGRISEMA, 1(1), 31–38.",
    "Akbar, B. R., Muslimin, M., & Anita. (2026). Analisis Proses Produksi terhadap Kualitas Bakpia dengan Metode Failure and Effect Analysis (FMEA) pada UMKM. JKTS, 4(3), 78–92.",
    "Kılcı, O., & Koklu, M. (2025). Automated Classification of Biscuit Quality Using YOLOv8 Models in Food Industry. Food Analytical Methods, 18, 815–829.",
]


@dataclass
class PipelineConfig:
    """Parameter yang mengontrol seluruh tahapan pipeline pengolahan citra."""

    target_size: int = 256
    median_kernel: int = 3
    roi_radius_ratio: float = 0.65
    glcm_levels: int = 64
    glcm_distance: int = 1
    glcm_angles: tuple[float, ...] = field(
        default_factory=lambda: (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
    )
    otsu_morph_kernel: int = 5
    demo_delay_sec: float = 0.0
    auto_save_csv: bool = True
