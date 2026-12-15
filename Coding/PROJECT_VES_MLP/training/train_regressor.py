"""
train_regressor.py
------------------
Training & Perbandingan 3 Arsitektur Model PyTorch MLP Regressor untuk skenario
2, 3, dan 4 lapisan:
1. Model_1_MLP_Baseline : MLP Standar (ReLU + Dropout)
2. Model_2_Deep_MLP_BN  : Deep MLP + BatchNorm + LeakyReLU + Dropout
3. Model_3_ResMLP_Skip  : Residual MLP (Skip Connection + LayerNorm + GELU)

Juga menjalankan benchmark 4 optimizer (Adam, AdamW, RMSprop, SGD) dan menyimpan
metrik TERPISAH Train / Validation / Test (MAE, RMSE, R2, Med. Rel. Error).
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ves_core import AB2_REF, LAYER_SCENARIOS, MODEL_ARCHITECTURES, build_torch_regressor


def resolve_paths():
    candidates = [
        os.path.join(PROJECT_DIR, "dataset"),
        "/content/drive/MyDrive/TUBES_DL/Data set terbaru VES Kelompok 03",
        "/content/drive/MyDrive/Data set terbaru VES Kelompok 03",
        "./dataset",
    ]
    data_dir = next((c for c in candidates if os.path.exists(os.path.join(c, "ves_synthetic_3layer.csv"))), None)
    if data_dir is None:
        raise FileNotFoundError("Dataset ves_synthetic_3layer.csv tidak ditemukan!")

    model_dir = (
        os.path.join(os.path.dirname(data_dir), "models")
        if "/content/drive" in data_dir
        else os.path.join(PROJECT_DIR, "models")
    )
    os.makedirs(model_dir, exist_ok=True)
    return data_dir, model_dir


def make_optimizer(opt_name, params, lr=1e-3, weight_decay=1e-4):
    if opt_name == "Adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif opt_name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif opt_name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    elif opt_name == "SGD":
        return torch.optim.SGD(params, lr=1e-2, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Optimizer tidak dikenal: {opt_name}")


def eval_split(model, device, X_s, y_log_true, scaler_y, target_cols):
    model.eval()
    with torch.no_grad():
        pred_s = model(torch.tensor(X_s, dtype=torch.float32, device=device)).cpu().numpy()
    y_pred_log = scaler_y.inverse_transform(pred_s)
    y_true_real = np.power(10.0, y_log_true)
    y_pred_real = np.power(10.0, y_pred_log)

    per_target = {}
    for i, col in enumerate(target_cols):
        mae_l = float(mean_absolute_error(y_log_true[:, i], y_pred_log[:, i]))
        rmse_l = float(np.sqrt(mean_squared_error(y_log_true[:, i], y_pred_log[:, i])))
        r2_l = float(r2_score(y_log_true[:, i], y_pred_log[:, i]))
        med_rel = float(np.median(np.abs(y_pred_real[:, i] - y_true_real[:, i]) / y_true_real[:, i]) * 100.0)
        per_target[col] = {
            "mae_log10": round(mae_l, 4),
            "rmse_log10": round(rmse_l, 4),
            "r2_log10": round(r2_l, 4),
            "median_rel_error_pct": round(med_rel, 2),
        }

    overall_mae = float(mean_absolute_error(y_log_true, y_pred_log))
    overall_rmse = float(np.sqrt(mean_squared_error(y_log_true, y_pred_log)))
    overall_r2 = float(np.mean([v["r2_log10"] for v in per_target.values()]))
    return {
        "mae_log10": round(overall_mae, 4),
        "rmse_log10": round(overall_rmse, 4),
        "mean_r2_log10": round(overall_r2, 4),
        "per_target": per_target,
    }


def train_one_model(
    X_tr_s, y_tr_s, X_va_s, y_va_s, y_tr_log, y_va_log, y_te_log, X_te_s,
    scaler_y, target_cols, arch_name="Model_1_MLP_Baseline", opt_name="AdamW",
    epochs=180, batch_size=64, lr=1e-3, dropout_p=0.10, ckpt_path=None, patience=25, seed=42
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_torch_regressor(X_tr_s.shape[1], y_tr_s.shape[1], dropout_p=dropout_p, arch_name=arch_name).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    optimizer = make_optimizer(opt_name, model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-5)
    criterion = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_va_s, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    history = {"train_loss": [], "val_loss": []}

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
            val_loss = float(criterion(model(X_va_t), y_va_t).item())

        scheduler.step(val_loss)
        history["train_loss"].append(round(ep_loss, 6))
        history["val_loss"].append(round(val_loss, 6))

        if val_loss < best_val_loss - 1e-6:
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

    if ckpt_path is not None:
        torch.save({
            "model_state_dict": best_state,
            "arch_name": arch_name,
            "in_dim": int(X_tr_s.shape[1]),
            "out_dim": int(y_tr_s.shape[1]),
            "dropout_p": dropout_p,
            "optimizer": opt_name,
            "n_params": n_params,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "target_cols": target_cols,
        }, ckpt_path)

    split_metrics = {
        "arch_name": arch_name,
        "n_params": n_params,
        "train_time_sec": elapsed,
        "best_epoch": best_epoch,
        "total_epochs_run": len(history["train_loss"]),
        "train": eval_split(model, device, X_tr_s, y_tr_log, scaler_y, target_cols),
        "val": eval_split(model, device, X_va_s, y_va_log, scaler_y, target_cols),
        "test": eval_split(model, device, X_te_s, y_te_log, scaler_y, target_cols),
    }
    return model, history, split_metrics


def prepare_data(csv_path, n_layers):
    df = pd.read_csv(csv_path)
    ab2_cols = [f"AB2_{val:g}m" for val in AB2_REF]
    target_cols = [f"rho{i}" for i in range(1, n_layers + 1)] + [f"h{i}" for i in range(1, n_layers)]

    X_log = np.log10(df[ab2_cols].values.astype(float))
    y_log = np.log10(df[target_cols].values.astype(float))

    idx_all = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, random_state=42)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=42)

    scaler_x = StandardScaler().fit(X_log[idx_tr])
    scaler_y = StandardScaler().fit(y_log[idx_tr])

    return (
        scaler_x.transform(X_log[idx_tr]),
        scaler_x.transform(X_log[idx_va]),
        scaler_x.transform(X_log[idx_te]),
        scaler_y.transform(y_log[idx_tr]),
        scaler_y.transform(y_log[idx_va]),
        y_log[idx_tr],
        y_log[idx_va],
        y_log[idx_te],
        scaler_x,
        scaler_y,
        target_cols,
    )


def main():
    data_dir, model_dir = resolve_paths()
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PyTorch Regressor: 3 Model x 3 Skenario] Device: {device_name}")

    # Bersihkan file model regressor lama agar tidak menumpuk
    for fn in os.listdir(model_dir):
        if fn.startswith("mlp_regressor") and fn.endswith(".pt"):
            os.remove(os.path.join(model_dir, fn))

    all_metrics = {"device": device_name, "dropout_p": 0.10, "architectures": MODEL_ARCHITECTURES, "models": {}}
    all_histories = {}

    for nl in LAYER_SCENARIOS:
        csv_p = os.path.join(data_dir, f"ves_synthetic_{nl}layer.csv")
        X_tr_s, X_va_s, X_te_s, y_tr_s, y_va_s, y_tr_l, y_va_l, y_te_l, sc_x, sc_y, tcols = prepare_data(csv_p, nl)
        joblib.dump({
            "scaler_x": sc_x,
            "scaler_y": sc_y,
            "ab2_ref": AB2_REF,
            "target_cols": tcols,
            "n_layers": nl,
        }, os.path.join(model_dir, f"scaler_ves_{nl}layer.joblib"))

        for arch_key in MODEL_ARCHITECTURES.keys():
            ckpt_path = os.path.join(model_dir, f"mlp_regressor_{arch_key}_{nl}layer.pt")
            _, hist, metrics = train_one_model(
                X_tr_s, y_tr_s, X_va_s, y_va_s, y_tr_l, y_va_l, y_te_l, X_te_s,
                sc_y, tcols, arch_name=arch_key, opt_name="AdamW", epochs=180, dropout_p=0.10, ckpt_path=ckpt_path
            )
            all_metrics["models"].setdefault(arch_key, {})[f"{nl}layer"] = metrics
            all_histories.setdefault(arch_key, {})[f"{nl}layer"] = hist
            print(
                f"  [{arch_key:<22} | {nl}L] Params={metrics['n_params']:>6} | Ep={metrics['best_epoch']:>3} | "
                f"Train MAE={metrics['train']['mae_log10']:.4f} | Val MAE={metrics['val']['mae_log10']:.4f} | "
                f"Test MAE={metrics['test']['mae_log10']:.4f} | Test R2={metrics['test']['mean_r2_log10']:.4f}"
            )

    # Ringkasan perbandingan 3 model (rata-rata Test MAE & R2 across 2L, 3L, 4L)
    model_summary = {}
    for arch_key in MODEL_ARCHITECTURES.keys():
        sc_dict = all_metrics["models"][arch_key]
        avg_mae = float(np.mean([sc_dict[f"{nl}layer"]["test"]["mae_log10"] for nl in LAYER_SCENARIOS]))
        avg_r2 = float(np.mean([sc_dict[f"{nl}layer"]["test"]["mean_r2_log10"] for nl in LAYER_SCENARIOS]))
        model_summary[arch_key] = {
            "avg_test_mae": round(avg_mae, 4),
            "avg_test_r2": round(avg_r2, 4),
            "n_params_3layer": sc_dict["3layer"]["n_params"],
        }
    best_arch = min(model_summary.keys(), key=lambda k: model_summary[k]["avg_test_mae"])
    all_metrics["summary"] = model_summary
    all_metrics["best_architecture"] = best_arch
    print(f"\n[RINGKASAN 3 MODEL REGRESSOR] Terbaik (Avg Test MAE terendah): {best_arch} -> {model_summary[best_arch]}")

    # Benchmark 4 Optimizer pada Skenario 3 Lapisan memakai Model terbaik
    print(f"\n=== BENCHMARK 4 OPTIMIZER ({best_arch} | 3 LAPISAN) ===")
    csv_3 = os.path.join(data_dir, "ves_synthetic_3layer.csv")
    X_tr_s, X_va_s, X_te_s, y_tr_s, y_va_s, y_tr_l, y_va_l, y_te_l, _, sc_y3, tcols3 = prepare_data(csv_3, 3)

    opt_results, opt_histories = {}, {}
    for opt_name in ["Adam", "AdamW", "RMSprop", "SGD"]:
        _, hist_o, met_o = train_one_model(
            X_tr_s, y_tr_s, X_va_s, y_va_s, y_tr_l, y_va_l, y_te_l, X_te_s,
            sc_y3, tcols3, arch_name=best_arch, opt_name=opt_name, epochs=130, dropout_p=0.10, ckpt_path=None
        )
        opt_results[opt_name] = {
            "best_epoch": met_o["best_epoch"],
            "train_mae": met_o["train"]["mae_log10"],
            "val_mae": met_o["val"]["mae_log10"],
            "test_mae": met_o["test"]["mae_log10"],
            "test_rmse": met_o["test"]["rmse_log10"],
            "test_r2": met_o["test"]["mean_r2_log10"],
        }
        opt_histories[opt_name] = hist_o
        print(f"  {opt_name:<8} | Test MAE: {met_o['test']['mae_log10']:.4f} | Test R2: {met_o['test']['mean_r2_log10']:.4f}")

    with open(os.path.join(model_dir, "metrics_regressor.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    with open(os.path.join(model_dir, "history_regressor.json"), "w", encoding="utf-8") as f:
        json.dump(all_histories, f, indent=2)
    with open(os.path.join(model_dir, "optimizer_comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"architecture": best_arch, "results": opt_results, "histories": opt_histories}, f, indent=2)

    print(f"[OK] Selesai menyimpan 9 model Regressor + metrik di: {model_dir}")


if __name__ == "__main__":
    main()
