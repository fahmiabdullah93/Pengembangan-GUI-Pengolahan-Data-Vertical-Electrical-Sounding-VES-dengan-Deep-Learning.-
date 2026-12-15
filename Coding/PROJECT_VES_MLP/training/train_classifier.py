"""
train_classifier.py
-------------------
Training & Perbandingan 3 Arsitektur Model PyTorch MLP Classifier untuk
klasifikasi 6 kelas litologi indikatif pada 54.000 baris lapisan (2L+3L+4L):
1. Model_1_MLP_Baseline : MLP Standar (ReLU + Dropout)
2. Model_2_Deep_MLP_BN  : Deep MLP + BatchNorm + LeakyReLU + Dropout
3. Model_3_ResMLP_Skip  : Residual MLP (Skip Connection + LayerNorm + GELU)

Split 70% Train / 15% Validation / 15% Test berdasarkan `sounding_id` (anti data leakage).
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ves_core import LITHOLOGY_CLASSES, MODEL_ARCHITECTURES, build_torch_classifier

FEATURE_COLS = ["log10_rho", "top_depth_m", "bottom_depth_m", "thickness_m", "layer_index"]


def resolve_paths():
    candidates = [
        os.path.join(PROJECT_DIR, "dataset"),
        "/content/drive/MyDrive/TUBES_DL/Data set terbaru VES Kelompok 03",
        "/content/drive/MyDrive/Data set terbaru VES Kelompok 03",
        "./dataset",
    ]
    data_dir = next((c for c in candidates if os.path.exists(os.path.join(c, "lithology_synthetic.csv"))), None)
    if data_dir is None:
        raise FileNotFoundError("File lithology_synthetic.csv tidak ditemukan!")

    model_dir = (
        os.path.join(os.path.dirname(data_dir), "models")
        if "/content/drive" in data_dir
        else os.path.join(PROJECT_DIR, "models")
    )
    os.makedirs(model_dir, exist_ok=True)
    return data_dir, model_dir


def eval_clf_split(model, device, X_s, y_true):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_s, dtype=torch.float32, device=device))
        y_pred = logits.argmax(dim=1).cpu().numpy()
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(prec), 4),
        "recall_weighted": round(float(rec), 4),
        "f1_weighted": round(float(f1), 4),
    }, y_pred


def train_one_classifier(arch_key, X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te, class_names, model_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    dropout_p = 0.20

    model = build_torch_classifier(len(FEATURE_COLS), len(class_names), dropout_p=dropout_p, arch_name=arch_key).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=256,
        shuffle=True,
        drop_last=True,
    )
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.long, device=device)

    epochs = 90
    patience = 18
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * len(xb)
            n_seen += len(xb)
        ep_loss /= max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            logits_v = model(X_va_t)
            val_loss = float(criterion(logits_v, y_va_t).item())
            val_acc = float((logits_v.argmax(dim=1) == y_va_t).float().mean().item())

        history["train_loss"].append(round(ep_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = ep
            wait = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1

        if wait >= patience:
            break

    elapsed = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    model.to(device)

    ckpt_path = os.path.join(model_dir, f"mlp_classifier_{arch_key}.pt")
    torch.save({
        "model_state_dict": best_state,
        "arch_name": arch_key,
        "in_dim": len(FEATURE_COLS),
        "num_classes": len(class_names),
        "dropout_p": dropout_p,
        "n_params": n_params,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }, ckpt_path)

    tr_m, _ = eval_clf_split(model, device, X_tr_s, y_tr)
    va_m, _ = eval_clf_split(model, device, X_va_s, y_va)
    te_m, y_pred_te = eval_clf_split(model, device, X_te_s, y_te)
    cm = confusion_matrix(y_te, y_pred_te)
    cls_rep = classification_report(y_te, y_pred_te, target_names=list(class_names), output_dict=True, zero_division=0)

    print(
        f"  [{arch_key:<22}] Params={n_params:>6} | Ep={best_epoch:>2} | "
        f"Train={tr_m['accuracy']*100:.2f}% | Val={va_m['accuracy']*100:.2f}% | Test={te_m['accuracy']*100:.2f}% | F1={te_m['f1_weighted']:.4f}"
    )

    metrics = {
        "arch_name": arch_key,
        "n_params": n_params,
        "train_time_sec": elapsed,
        "best_epoch": best_epoch,
        "splits": {"train": tr_m, "val": va_m, "test": te_m},
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_rep,
    }
    return metrics, history


def main():
    data_dir, model_dir = resolve_paths()
    df = pd.read_csv(os.path.join(data_dir, "lithology_synthetic.csv"))
    df["log10_rho"] = np.log10(np.maximum(df["rho_layer_ohmm"].values.astype(float), 1e-3))

    # Bersihkan file classifier lama
    for fn in os.listdir(model_dir):
        if fn.startswith("mlp_classifier") and fn.endswith(".pt"):
            os.remove(os.path.join(model_dir, fn))

    uniq_sids = df["sounding_id"].unique()
    sid_tr, sid_tmp = train_test_split(uniq_sids, test_size=0.30, random_state=42)
    sid_va, sid_te = train_test_split(sid_tmp, test_size=0.50, random_state=42)

    m_tr = df["sounding_id"].isin(sid_tr).values
    m_va = df["sounding_id"].isin(sid_va).values
    m_te = df["sounding_id"].isin(sid_te).values

    le = LabelEncoder().fit(LITHOLOGY_CLASSES)
    y_all = le.transform(df["lithology_label"].values)
    X_all = df[FEATURE_COLS].values.astype(float)

    scaler = StandardScaler().fit(X_all[m_tr])
    X_tr_s = scaler.transform(X_all[m_tr])
    X_va_s = scaler.transform(X_all[m_va])
    X_te_s = scaler.transform(X_all[m_te])

    y_tr, y_va, y_te = y_all[m_tr], y_all[m_va], y_all[m_te]

    joblib.dump({
        "scaler": scaler,
        "label_encoder": le,
        "feature_cols": FEATURE_COLS,
    }, os.path.join(model_dir, "scaler_lithology.joblib"))

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PyTorch Classifier: 3 Model] Device: {device_name} | Sampel: {len(df)}")

    all_metrics = {"device": device_name, "dropout_p": 0.20, "classes": list(le.classes_), "models": {}}
    all_histories = {}

    for arch_key in MODEL_ARCHITECTURES.keys():
        met, hist = train_one_classifier(arch_key, X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te, le.classes_, model_dir)
        all_metrics["models"][arch_key] = met
        all_histories[arch_key] = hist

    best_clf = max(all_metrics["models"].keys(), key=lambda k: all_metrics["models"][k]["splits"]["test"]["accuracy"])
    all_metrics["best_architecture"] = best_clf
    print(f"\n[RINGKASAN 3 MODEL CLASSIFIER] Terbaik: {best_clf} (Test Acc: {all_metrics['models'][best_clf]['splits']['test']['accuracy']*100:.2f}%)")

    with open(os.path.join(model_dir, "metrics_classifier.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    with open(os.path.join(model_dir, "history_classifier.json"), "w", encoding="utf-8") as f:
        json.dump(all_histories, f, indent=2)


if __name__ == "__main__":
    main()
