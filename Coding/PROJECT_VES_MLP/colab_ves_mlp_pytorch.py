# ============================================================================
# TUGAS BESAR DEEP LEARNING - TEKNIK GEOFISIKA ITERA (KELOMPOK 03)
# ============================================================================
# Judul  : Pengembangan GUI Pengolahan Data Vertical Electrical Sounding (VES)
#          Menggunakan Integrasi Multi-Layer Perceptron (MLP) dan Least Squares
#          untuk Prediksi Parameter Model Bawah Permukaan
# Revisi : 3 Arsitektur Model PyTorch (MLP Baseline, Deep BN-MLP, Residual MLP)
#          x Multi-Skenario (2L, 3L, 4L) + Benchmark 4 Optimizer + Classifier
# ============================================================================
# Petunjuk Google Colab (GPU CUDA):
# 1. Upload folder "Data set terbaru VES Kelompok 03" ke Google Drive Anda di:
#    My Drive/TUBES_DL/Data set terbaru VES Kelompok 03/
# 2. Aktifkan GPU: Runtime > Change runtime type > T4 GPU
# 3. Jalankan script ini atau langsung eksekusi training/train_regressor.py & train_classifier.py.
# ============================================================================

# !pip install -q torch scikit-learn scipy pandas openpyxl joblib matplotlib seaborn streamlit

import os
import sys
import torch

# ============================================================================
# KONFIGURASI HYPERPARAMETER TRAINING (LEARNING RATE, EPOCH, DROPOUT, BATCH)
# ============================================================================
LEARNING_RATE     = 1e-3
WEIGHT_DECAY      = 1e-4
DROPOUT_REG       = 0.10
DROPOUT_CLF       = 0.20
EPOCHS_REGRESSOR  = 180
EPOCHS_CLASSIFIER = 90
BATCH_SIZE_REG    = 64
BATCH_SIZE_CLF    = 256
LAYER_SCENARIOS   = (2, 3, 4)

try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
TRAIN_DIR = os.path.join(SCRIPT_DIR, 'training')
if os.path.isdir(TRAIN_DIR) and TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Kelompok 03 | PyTorch Device: {device} | LR={LEARNING_RATE} | Epochs={EPOCHS_REGRESSOR}/{EPOCHS_CLASSIFIER}")

if os.path.exists(os.path.join(TRAIN_DIR, 'train_regressor.py')):
    import train_regressor
    import train_classifier
    print("\n>>> MENJALANKAN TRAINING & PERBANDINGAN 3 MODEL REGRESSOR (2L, 3L, 4L) + 4 OPTIMIZER <<<")
    train_regressor.main()
    print("\n>>> MENJALANKAN TRAINING & PERBANDINGAN 3 MODEL CLASSIFIER <<<")
    train_classifier.main()
else:
    raise FileNotFoundError(
        "Folder 'training/' tidak ditemukan di sebelah colab_ves_mlp_pytorch.py. "
        "Pastikan seluruh folder PROJECT_VES_MLP ikut terunggah ke Colab / Drive."
    )
