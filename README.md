# Analisis Karakteristik Warna dan Tekstur Citra Digital untuk Identifikasi Tingkat Kematangan Produk Bakpia Pathok

Pipeline pengolahan citra digital berbasis Python dan aplikasi web interaktif Streamlit untuk menganalisis serta membandingkan karakteristik warna (**RGB**, **HSV**, **CIE Lab**) dan tekstur (**Masked Haralick GLCM**) kulit bakpia pathok putih pada tiga kondisi kematangan (**Undercooked**, **Cooked**, dan **Overcooked**).

Proyek mata kuliah **Pengolahan Citra Digital** ini menggunakan studi kasus produsen rumahan **Doyan Bakpia (Sleman, Yogyakarta)** dengan referensi metodologi utama **Archandani (2022)**.

## Informasi Akademik & Tim Pengembang

* **Mata Kuliah:** Pengolahan Citra Digital
* **Dosen Pengampu:** Pipit Utami, S.Pd.T., M.Pd.
* **Anggota Kelompok:**
  * Eurecsan Dewantoro Putro (`24051130026`)
  * Tsabitah Sarah (`24051130031`)

## Struktur Repositori

```text
analisiskematanganbakpia/
├── app.py                                           # Aplikasi Streamlit 4-State (Setup -> Input -> Proses -> Hasil)
├── run_pipeline.py                                  # Runner CLI untuk eksekusi batch & ekspor CSV
├── requirements.txt                                 # Dependensi Python
├── Laporan_Proyek_Bakpia_Pathok.docx                # Laporan proyek lengkap
├── Konten_Poster_Proyek_Final_Bakpia_Pathok.docx    # Naskah induk konten poster presentasi final
├── Presentasi Proyek.pdf                            # Bahan presentasi awal
├── .streamlit/
│   └── config.toml                                  # Konfigurasi tema terang Streamlit
├── dataset/
│   ├── undercooked/                                 # Sampel citra kurang matang / mentah (3 citra)
│   ├── cooked/                                      # Sampel citra matang optimal (3 citra)
│   ├── overcooked/                                  # Sampel citra terlalu matang / gosong (3 citra)
│   ├── raw_frames/                                  # Bingkai sumber hasil ekstraksi video TikTok
│   └── metadata.csv                                 # Dokumentasi sumber video & catatan QC
├── src/
│   ├── config.py                                    # Konstanta proyek & PipelineConfig
│   ├── io_loader.py                                 # Loader bytes/folder, konversi RGBA->RGB, pemeriksaan resolusi
│   ├── preprocessing.py                             # Adaptive Resize (256x256) & Median Filter (3x3)
│   ├── roi.py                                       # Circular Center ROI Mask & pembanding Otsu + Morfologi
│   ├── features_color.py                            # Cabang A (Baseline): 36 Color Moments (RGB, HSV, CIE Lab)
│   ├── features_texture.py                          # Cabang B (Pembanding): Masked Haralick GLCM (5 fitur, 4 sudut)
│   ├── evaluation.py                                # FDR, Silhouette, DBI, Inter/Intra Ratio, PCA 2D, Error Analysis
│   ├── pipeline.py                                  # Orkestrator 6 tahap dengan progress event callback
│   ├── charts.py                                    # Visualisasi Plotly tema terang (Histogram, Boxplot, GLCM, PCA, FDR)
│   └── ui_components.py                             # Komponen antarmuka Streamlit terstandar
├── tests/
│   └── test_pipeline.py                             # Unit test otomatis (pytest)
└── outputs/
    ├── features_all_samples.csv                     # Tabel 41 fitur per sampel
    ├── summary_by_category.csv                      # Statistik Mean, Std, Min, Max per kategori
    ├── method_comparison.csv                        # Perbandingan metrik separabilitas 5 skema
    └── poster_assets/                               # 11 aset grafik & inspeksi visual 300 DPI siap poster (CIE Lab/RGB/HSV, GLCM, PCA, FDR)
```

## Cara Menjalankan Proyek

### 1. Kloning Repositori & Instalasi Dependensi

```bash
git clone https://github.com/Eurecsanstd/analisiskematanganbakpia.git
cd analisiskematanganbakpia
python -m venv .venv
```

Aktifkan virtual environment lalu pasang dependensi:

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web Streamlit (4-State Interactive Runner)

```bash
streamlit run app.py
```

Alur kerja antarmuka:
1. **Halaman Awal (`setup`):** Atur parameter pipeline (*Resize*, *Median Filter*, *Radius Circular ROI*, *Level & Jarak GLCM*), aktifkan *Mode Demo Presentasi* atau *Auto-Save CSV* bila diperlukan, lalu klik **Mulai**.
2. **Panel Input (`input`):** Unggah citra pada tiga kategori (**Undercooked**, **Cooked**, **Overcooked**) atau klik **Muat Dataset Bawaan (dataset/)**, lalu klik **Proses Pipeline** (tersedia tombol **Kembali** dan **Urungkan Reset**).
3. **Halaman Pipeline Proses (`processing`):** Pantau *stepper* 6 tahap, bilah progres, log eksekusi, dan pratinjau visual bertahap secara langsung.
4. **Halaman Hasil (`results`):** Telusuri ringkasan hasil, inspeksi Preprocessing & ROI (Circular ROI vs Otsu), analisis warna (CIE Lab/HSV/RGB), analisis tekstur Masked GLCM, perbandingan 5 skema + PCA 2D + Top-10 FDR, *Error Analysis*, dan unduh CSV. Tombol **Kembali ke Halaman Awal** tersedia di bagian atas dan bawah halaman.

### 3. Menjalankan via CLI (Tanpa Browser)

```bash
python run_pipeline.py
```

Skrip ini memproses seluruh citra di `dataset/` dan mengekspor 3 berkas CSV ringkasan ke folder `outputs/`.

### 4. Menjalankan Unit Test

```bash
pytest tests/test_pipeline.py -v
```

## Ringkasan Hasil Evaluasi (9 Sampel Terkurasi)

Pipeline mengekstraksi **41 fitur** per citra (`36 Color Moments` + `5 Masked Haralick GLCM`) dan membandingkan lima skema fitur setelah standardisasi Z-Score:

| Skema Metode | Fitur | Silhouette Score | Davies-Bouldin Index (DBI) | Jarak Antar-Kelas | Jarak Dalam-Kelas | Rasio Inter/Intra |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RGB Saja (Baseline Awal)** | 12 | 0.4498 | 0.7741 | 5.0631 | 1.4542 | 3.4816 |
| **HSV Saja** | 12 | 0.3594 | 0.9103 | 4.7123 | 1.8010 | 2.6164 |
| **CIE Lab Saja (Warna Terbaik)** | 12 | 0.5094 | **0.6920** | 5.2277 | 1.4714 | 3.5528 |
| **GLCM Saja (Tekstur)** | 5 | **0.5110** | 0.7600 | 3.3565 | **0.7383** | **4.5461** |
| **CIE Lab + GLCM (Warna + Tekstur)** | 17 | 0.5086 | 0.7262 | **6.2366** | 1.6973 | 3.6744 |

## Menambah atau Mengganti Sampel Gambar

Tambahkan atau ganti berkas `.png`/`.jpg` di dalam `dataset/undercooked/`, `dataset/cooked/`, dan `dataset/overcooked/` (atau unggah langsung lewat Panel Input Streamlit). Seluruh statistik, grafik, dan analisis akan otomatis dihitung ulang secara dinamis.
