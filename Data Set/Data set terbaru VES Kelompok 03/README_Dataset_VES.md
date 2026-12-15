# Dataset Terpadu VES 1D & Litologi — Kelompok 03 Teknik Geofisika ITERA

Folder ini berisi gabungan **dataset sintetis multi-skenario (2, 3, & 4 lapisan)** dan **data pengukuran lapangan** milik Kelompok 03 untuk proyek **"Pengembangan GUI Pengolahan Data Vertical Electrical Sounding (VES) Menggunakan Integrasi Multi-Layer Perceptron (MLP) dan Least Squares untuk Prediksi Parameter Model Bawah Permukaan"**.

## 1. Dataset Sintetis (Dibangkitkan dari `VES1D()` Koefoed Filter)
- `ves_synthetic_2layer.csv` — 6.000 kurva sounding 2 lapisan (20 titik AB/2 `1,5–150 m` -> target `rho1, rho2, h1`).
- `ves_synthetic_3layer.csv` — 6.000 kurva sounding 3 lapisan (20 titik AB/2 `1,5–150 m` -> target `rho1, rho2, rho3, h1, h2`).
- `ves_synthetic_4layer.csv` — 6.000 kurva sounding 4 lapisan (20 titik AB/2 `1,5–150 m` -> target `rho1, rho2, rho3, rho4, h1, h2, h3`).
- `lithology_synthetic.csv` — 54.000 baris lapisan gabungan variasi 2L, 3L, dan 4L dengan kolom `sounding_id` unik (untuk pemisahan Train/Val/Test 70/15/15 anti-*data leakage*).
- `eda_summary.json` — Ringkasan hasil *Exploratory Data Analysis* (EDA) untuk seluruh dataset sintetis dan data lapangan.

## 2. Data Pengukuran Lapangan (`.xlsx`)
- `DATA VES KERLAP 2026.xlsx` (21 titik pengukuran)
- `Data_Kerja Praktik_VES_1.xlsx` (15 titik pengukuran)
- `Data_Kerja Praktik_VES_2.xlsx` (17 titik pengukuran)
- `Data_Geolistrik_Formatted.xlsx` (`Data Lintasan 1`: 18 titik, `Data Lintasan 2`: 17 titik)

## 3. Cara Menghubungkan ke Google Colab (GPU CUDA)
1. Upload folder `Data set terbaru VES Kelompok 03/` ke Google Drive di:
   `My Drive/TUBES_DL/Data set terbaru VES Kelompok 03/`
2. Jalankan `Data/Coding/PROJECT_VES_MLP/colab_ves_mlp_pytorch.py` pada Google Colab **T4 GPU**.
