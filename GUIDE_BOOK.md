# Guide Book Aplikasi VES 1D (3 Model PyTorch MLP x 2/3/4 Lapisan + Least Squares) — Kelompok 03

## 1. Pilihan 3 Arsitektur Model Deep Learning
1. **Model 1 (`Model_1_MLP_Baseline`):** MLP Standar (ReLU + Dropout)
2. **Model 2 (`Model_2_Deep_MLP_BN`):** Deep MLP + BatchNorm + LeakyReLU + Dropout
3. **Model 3 (`Model_3_ResMLP_Skip`):** Residual MLP (Skip Connection + LayerNorm + GELU + Dropout)

## 2. Langkah Menjalankan Aplikasi
- **Streamlit Web App:** `py -3.10 -m streamlit run web_app_ves_mlp.py`
- **Tkinter Desktop GUI:** `py -3.10 main_gui.py`

## 3. Alur Pemakaian di Aplikasi
1. Pilih dataset lapangan bawaan atau upload Excel (`.xlsx`) beserta sheet-nya.
2. Pilih **Arsitektur Model PyTorch** (`Model 1`, `Model 2`, atau `Model 3`) dan **Skenario Lapisan** (`2L`, `3L`, `4L`, atau `Bandingkan Semua`).
3. Gunakan tab **Bandingkan 3 Arsitektur Model pada Data Ini** (Streamlit) atau tombol **3. Bandingkan 3 Arsitektur Model** (GUI) untuk membandingkan kinerja ketiga model langsung pada data Anda.
4. Ekspor hasil inversi dan litologi indikatif ke Excel 5 sheet.
