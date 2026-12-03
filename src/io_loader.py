"""Modul akuisisi dan pemuatan citra dari unggahan Streamlit maupun folder dataset."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.config import CATEGORIES

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class ImageSample:
    """Representasi satu sampel citra bakpia sebelum diproses."""

    sample_id: str
    filename: str
    category: str
    rgb_original: np.ndarray
    orig_width: int
    orig_height: int
    orig_mode: str
    upscaled_flag: bool
    aspect_warning: bool
    source_type: str = "upload"


def load_image_bytes(
    raw_bytes: bytes,
    filename: str,
    category: str,
    target_size: int = 256,
    source_type: str = "upload",
    sample_id: str | None = None,
) -> ImageSample:
    """Membaca bytes citra, mengonversi RGBA/Grayscale ke RGB uint8, dan mencatat info QC."""
    if category not in CATEGORIES:
        raise ValueError(f"Kategori tidak valid: {category}. Harus salah satu dari {CATEGORIES}.")

    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        orig_mode = im.mode
        orig_width, orig_height = im.size
        if orig_mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            rgb_img = bg
        else:
            rgb_img = im.convert("RGB")
        rgb_array = np.asarray(rgb_img, dtype=np.uint8)

    upscaled_flag = min(orig_width, orig_height) < target_size
    aspect_ratio = orig_width / max(orig_height, 1)
    aspect_warning = abs(aspect_ratio - 1.0) > 0.15
    sid = sample_id or f"{category}__{Path(filename).stem}"

    return ImageSample(
        sample_id=sid,
        filename=filename,
        category=category,
        rgb_original=rgb_array,
        orig_width=orig_width,
        orig_height=orig_height,
        orig_mode=orig_mode,
        upscaled_flag=upscaled_flag,
        aspect_warning=aspect_warning,
        source_type=source_type,
    )


def load_dataset_folder(dataset_dir: str | Path, target_size: int = 256) -> list[ImageSample]:
    """Memuat seluruh sampel citra dari subfolder undercooked/, cooked/, dan overcooked/."""
    base = Path(dataset_dir)
    samples: list[ImageSample] = []

    for cat in CATEGORIES:
        cat_dir = base / cat
        if not cat_dir.exists():
            continue
        files = sorted(
            p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for idx, file_path in enumerate(files, start=1):
            raw_bytes = file_path.read_bytes()
            sid = f"{cat[:3].upper()}-{idx:02d}"
            samples.append(
                load_image_bytes(
                    raw_bytes=raw_bytes,
                    filename=file_path.name,
                    category=cat,
                    target_size=target_size,
                    source_type="dataset",
                    sample_id=sid,
                )
            )
    return samples


def load_metadata_csv(dataset_dir: str | Path) -> pd.DataFrame | None:
    """Membaca file metadata.csv jika tersedia di folder dataset."""
    meta_path = Path(dataset_dir) / "metadata.csv"
    if not meta_path.exists():
        return None
    return pd.read_csv(meta_path, encoding="utf-8")
