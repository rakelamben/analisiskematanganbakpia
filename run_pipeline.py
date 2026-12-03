"""Entry point CLI untuk menjalankan seluruh pipeline tanpa antarmuka Streamlit."""

from __future__ import annotations

from src.config import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_DIR, PipelineConfig
from src.io_loader import load_dataset_folder
from src.pipeline import PipelineEvent, run_pipeline


def _cli_progress(event: PipelineEvent) -> None:
    pct = int(round(event.progress * 100))
    print(f"[{pct:3d}%] ({event.status.upper():7s}) {event.stage_name} -> {event.message}")


def main() -> None:
    config = PipelineConfig()
    samples = load_dataset_folder(DEFAULT_DATASET_DIR, target_size=config.target_size)
    if not samples:
        raise RuntimeError(f"Tidak ada citra ditemukan di {DEFAULT_DATASET_DIR}")

    result = run_pipeline(
        samples=samples,
        config=config,
        on_progress=_cli_progress,
        output_dir=DEFAULT_OUTPUT_DIR,
    )

    print("\n=== RATA-RATA Lab L* PER KATEGORI ===")
    lab_summary = (
        result.features_df.groupby("category")[["Lab_L_mean", "Lab_a_mean", "Lab_b_mean", "GLCM_contrast", "GLCM_entropy"]]
        .mean()
        .reindex(["undercooked", "cooked", "overcooked"])
    )
    print(lab_summary.round(3).to_string())

    print("\n=== PERBANDINGAN 5 SKEMA FITUR ===")
    print(result.method_comparison_df.round(4).to_string(index=False))
    print(f"\nFile CSV disimpan di: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
