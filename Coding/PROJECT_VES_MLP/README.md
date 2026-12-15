# GUI Pengolahan Data VES 1D: Integrasi 3 Arsitektur PyTorch MLP & Least Squares (Kelompok 3)

Aplikasi Desktop (**Tkinter**) dan Web Interaktif (**Streamlit**) untuk inversi data geolistrik *Vertical Electrical Sounding* (VES) 1D dengan **3 pilihan model Deep Learning PyTorch** (`MLP Baseline`, `Deep MLP + BatchNorm`, dan `Residual MLP`), **multi-skenario jumlah lapisan (`2`, `3`, dan `4` lapisan)**, grafik **overlay perbandingan**, serta klasifikasi litologi indikatif.

**Kelompok 3 — Program Studi Teknik Geofisika, Institut Teknologi Sumatera (ITERA)**

---

## 3 Arsitektur Model yang Dibandingkan & Tersedia di Aplikasi
1. **Model 1 (`Model_1_MLP_Baseline`):** MLP Standar (`128 → 64 → 32` reg / `64 → 32 → 16` clf) + `ReLU` + `Dropout`
2. **Model 2 (`Model_2_Deep_MLP_BN`):** Deep MLP (`256 → 128 → 64 → 32`) + `BatchNorm1d` + `LeakyReLU` + `Dropout`
3. **Model 3 (`Model_3_ResMLP_Skip`):** Residual MLP (Blok Skip Connection `x + F(LayerNorm(x))`) + `GELU` + `Dropout`

Pengguna dapat memilih salah satu dari ketiga model di sidebar/panel aplikasi **maupun** membandingkan langsung kinerja ketiganya pada data lapangan yang diunggah.

## Fitur Utama Lainnya
- **Skenario 2, 3, dan 4 Lapisan + Mode Overlay:** Membandingkan kurva kalkulasi dan profil lapisan skenario 2L, 3L, dan 4L dalam satu grafik.
- **Benchmark 4 Optimizer (`Adam`, `AdamW`, `RMSprop`, `SGD`)** & evaluasi terpisah **Train / Validation / Test**.
- **Parser Excel Cerdas:** Mendukung multi-sheet, variasi penamaan kolom, pemulihan baris tergeser (*DATA VES KERLAP 2026*), faktor `K` kustom, serta deteksi otomatis satuan tegangan (`mV` vs `V`).

## Cara Menjalankan
```bash
pip install -r requirements.txt
# Web App Streamlit:
py -3.10 -m streamlit run web_app_ves_mlp.py
# GUI Desktop Tkinter:
py -3.10 main_gui.py
# Training ulang 3 Model x 3 Skenario + Classifier:
py -3.10 training/train_regressor.py
py -3.10 training/train_classifier.py
```

## Catatan Ilmiah & Referensi
- **Batas Klaim Ilmiah:** Klasifikasi litologi dihasilkan dari model sintetis sehingga bersifat **indikatif** dan memerlukan validasi pemboran/geologi lokal.
- **Referensi:** Koefoed (1979), He et al. (2016) *Residual Learning*, Ioffe & Szegedy (2015) *BatchNorm*, Paszke et al. (2019) *PyTorch*, Virtanen et al. (2020) *SciPy*, Bormann et al. (2020) *FORCE 2020*.
