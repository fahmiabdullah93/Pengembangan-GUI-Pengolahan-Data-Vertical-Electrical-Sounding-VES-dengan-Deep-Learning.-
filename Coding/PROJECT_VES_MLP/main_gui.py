"""
main_gui.py
-----------
Aplikasi GUI Desktop (Tkinter) Pengolahan Data Vertical Electrical Sounding (VES)
Menggunakan Integrasi 3 Pilihan Model PyTorch MLP dan Least Squares
untuk Skenario 2, 3, dan 4 Lapisan + Perbandingan Overlay & Klasifikasi Litologi.

Kelompok 3 — Program Studi Teknik Geofisika ITERA
"""

import os
import sys
import json
import joblib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.join(PROJECT_DIR, "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from ves_core import (
    LAYER_SCENARIOS,
    LITHOLOGY_DESCRIPTIONS,
    MODEL_ARCHITECTURES,
    VES1D,
    VESInversion,
    build_torch_classifier,
    build_torch_regressor,
    compute_layer_depths,
    interpolate_ves_curve,
    list_excel_sheets,
    load_ves_excel,
)

LITH_COLORS = {
    "Lempung": "#8D6E63",
    "Lempung Pasiran": "#D7CCC8",
    "Pasir": "#FFF59D",
    "Kerikil": "#FFB74D",
    "Batuan Lapuk": "#A1887F",
    "Batuan Kompak": "#78909C",
}

SCENARIO_COLORS = {2: "#E65100", 3: "#1565C0", 4: "#2E7D32"}
ARCH_COLORS = {
    "Model_1_MLP_Baseline": "#1565C0",
    "Model_2_Deep_MLP_BN": "#2E7D32",
    "Model_3_ResMLP_Skip": "#8E24AA",
}


class VESMLPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("GUI Inversi Geolistrik VES 1D (3-Model PyTorch MLP + Least Squares) - Kelompok 3")
        self.root.geometry("1340x830")

        self.df = None
        self.current_file = None
        self.results_by_n = {}
        self.best_n = 3
        self.cmp3_results = {}

        self.models_dir = os.path.join(PROJECT_DIR, "models")
        self.results_dir = os.path.join(PROJECT_DIR, "results")
        os.makedirs(self.results_dir, exist_ok=True)

        self.reg_models = {}
        self.clf_models = {}
        self.clf_meta = None
        self.best_arch = "Model_1_MLP_Baseline"
        self._load_models()
        self._build_ui()

    def _load_models(self):
        try:
            mreg_p = os.path.join(self.models_dir, "metrics_regressor.json")
            if os.path.exists(mreg_p):
                with open(mreg_p, encoding="utf-8") as f:
                    self.best_arch = json.load(f).get("best_architecture", self.best_arch)

            scalers_reg = {}
            for nl in LAYER_SCENARIOS:
                sc_p = os.path.join(self.models_dir, f"scaler_ves_{nl}layer.joblib")
                if os.path.exists(sc_p):
                    scalers_reg[nl] = joblib.load(sc_p)

            for arch_key in MODEL_ARCHITECTURES.keys():
                self.reg_models[arch_key] = {}
                for nl in LAYER_SCENARIOS:
                    ckpt_p = os.path.join(self.models_dir, f"mlp_regressor_{arch_key}_{nl}layer.pt")
                    if os.path.exists(ckpt_p) and nl in scalers_reg:
                        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                        net = build_torch_regressor(
                            ckpt["in_dim"], ckpt["out_dim"], dropout_p=ckpt.get("dropout_p", 0.10), arch_name=arch_key
                        )
                        net.load_state_dict(ckpt["model_state_dict"])
                        net.eval()
                        self.reg_models[arch_key][nl] = (net, scalers_reg[nl])

            clf_sc = os.path.join(self.models_dir, "scaler_lithology.joblib")
            if os.path.exists(clf_sc):
                self.clf_meta = joblib.load(clf_sc)
            for arch_key in MODEL_ARCHITECTURES.keys():
                ckpt_c_p = os.path.join(self.models_dir, f"mlp_classifier_{arch_key}.pt")
                if os.path.exists(ckpt_c_p) and self.clf_meta is not None:
                    ckpt_c = torch.load(ckpt_c_p, map_location="cpu", weights_only=False)
                    net_c = build_torch_classifier(
                        ckpt_c["in_dim"], ckpt_c["num_classes"], dropout_p=ckpt_c.get("dropout_p", 0.20), arch_name=arch_key
                    )
                    net_c.load_state_dict(ckpt_c["model_state_dict"])
                    net_c.eval()
                    self.clf_models[arch_key] = net_c
        except Exception as e:
            print(f"[WARN] Gagal memuat model PyTorch: {e}")

    def _build_ui(self):
        left = tk.Frame(self.root, width=370, padx=10, pady=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        tk.Button(left, text="Input File Excel VES", command=self.load_excel, bg="#E3F2FD", font=("Segoe UI", 9, "bold")).pack(fill=tk.X, pady=3)
        self.file_label = tk.Label(left, text="Belum ada file dimuat", fg="gray", wraplength=345, justify=tk.LEFT)
        self.file_label.pack(fill=tk.X, pady=(0, 3))

        row_sh = tk.Frame(left)
        row_sh.pack(fill=tk.X, pady=2)
        tk.Label(row_sh, text="Sheet:", width=11, anchor="w").pack(side=tk.LEFT)
        self.sheet_var = tk.StringVar(value="")
        self.sheet_cb = ttk.Combobox(row_sh, textvariable=self.sheet_var, state="readonly")
        self.sheet_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.sheet_cb.bind("<<ComboboxSelected>>", lambda e: self.reload_current_excel())

        row_cfg = tk.Frame(left)
        row_cfg.pack(fill=tk.X, pady=2)
        tk.Label(row_cfg, text="Konfigurasi:", width=11, anchor="w").pack(side=tk.LEFT)
        self.config_var = tk.StringVar(value="Schlumberger")
        self.config_cb = ttk.Combobox(
            row_cfg, textvariable=self.config_var,
            values=["Schlumberger", "Wenner", "Dipole-Dipole", "Pole-Dipole", "Pole-Pole"],
            state="readonly",
        )
        self.config_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.config_cb.bind("<<ComboboxSelected>>", lambda e: self.reload_current_excel())

        row_v = tk.Frame(left)
        row_v.pack(fill=tk.X, pady=2)
        tk.Label(row_v, text="Satuan V:", width=11, anchor="w").pack(side=tk.LEFT)
        self.vunit_var = tk.StringVar(value="auto")
        self.vunit_cb = ttk.Combobox(row_v, textvariable=self.vunit_var, values=["auto", "mV", "V"], state="readonly")
        self.vunit_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.vunit_cb.bind("<<ComboboxSelected>>", lambda e: self.reload_current_excel())

        tk.Label(left, text="Pilihan Model Deep Learning:", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(5, 1))
        arch_labels = [MODEL_ARCHITECTURES[k] for k in MODEL_ARCHITECTURES.keys()]
        self.label_to_arch = {MODEL_ARCHITECTURES[k]: k for k in MODEL_ARCHITECTURES.keys()}
        self.arch_var = tk.StringVar(value=MODEL_ARCHITECTURES.get(self.best_arch, arch_labels[0]))
        self.arch_cb = ttk.Combobox(left, textvariable=self.arch_var, values=arch_labels, state="readonly")
        self.arch_cb.pack(fill=tk.X, pady=2)

        tk.Label(left, text="Skenario Jumlah Lapisan:", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 1))
        self.scenario_var = tk.StringVar(value="Bandingkan Semua (2, 3, & 4 Lapisan)")
        self.scenario_cb = ttk.Combobox(
            left,
            textvariable=self.scenario_var,
            values=[
                "Bandingkan Semua (2, 3, & 4 Lapisan)",
                "2 Lapisan (PyTorch MLP + LS)",
                "3 Lapisan (PyTorch MLP + LS)",
                "4 Lapisan (PyTorch MLP + LS)",
            ],
            state="readonly",
        )
        self.scenario_cb.pack(fill=tk.X, pady=2)
        self.scenario_cb.bind("<<ComboboxSelected>>", self.on_scenario_change)

        tk.Label(left, text="Rho Awal (Ohm.m) — mode tunggal").pack(anchor="w")
        self.rho_var = tk.StringVar(value="100,200,30")
        tk.Entry(left, textvariable=self.rho_var).pack(fill=tk.X, pady=2)

        tk.Label(left, text="Tebal Awal (m) — mode tunggal").pack(anchor="w")
        self.h_var = tk.StringVar(value="5,15")
        tk.Entry(left, textvariable=self.h_var).pack(fill=tk.X, pady=2)

        tk.Label(left, text="Maksimum Iterasi Least Squares").pack(anchor="w")
        self.iter_var = tk.IntVar(value=300)
        tk.Entry(left, textvariable=self.iter_var).pack(fill=tk.X, pady=2)

        tk.Button(left, text="1. Prediksi Model Awal (PyTorch MLP)", command=self.run_mlp_initial, bg="#FFF9C4").pack(fill=tk.X, pady=2)
        tk.Button(left, text="2. Run Inversi (2/3/4 Lapisan Overlay)", command=self.run_inversion, bg="#C8E6C9", font=("Segoe UI", 9, "bold")).pack(fill=tk.X, pady=2)
        tk.Button(left, text="3. Bandingkan 3 Arsitektur Model", command=self.compare_3_models, bg="#E1BEE7", font=("Segoe UI", 9, "bold")).pack(fill=tk.X, pady=2)
        tk.Button(left, text="4. Simpan Hasil Excel (Multi-Sheet)", command=self.save_excel).pack(fill=tk.X, pady=2)

        self.summary = tk.Text(left, height=16, font=("Consolas", 9))
        self.summary.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        right = tk.Frame(self.root, padx=6, pady=6)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        table_frame = tk.Frame(right)
        table_frame.pack(fill=tk.X)

        cols = ("AB2", "MN2", "I", "V", "RHOA_OBS")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=7)
        headers = {"AB2": "AB/2 (m)", "MN2": "MN/2 (m)", "I": "I (mA)", "V": "V", "RHOA_OBS": "Rho_a (Ohm.m)"}
        for col in cols:
            self.tree.heading(col, text=headers[col])
            self.tree.column(col, width=110, anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.X, expand=True)

        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self.fig = plt.Figure(figsize=(9.5, 5.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def _current_arch_key(self):
        return self.label_to_arch.get(self.arch_var.get(), "Model_1_MLP_Baseline")

    def on_scenario_change(self, event=None):
        sc = self.scenario_var.get()
        if "2 Lapisan" in sc:
            self.rho_var.set("100,40")
            self.h_var.set("8")
        elif "4 Lapisan" in sc:
            self.rho_var.set("100,60,150,30")
            self.h_var.set("3,8,20")
        else:
            self.rho_var.set("100,200,30")
            self.h_var.set("5,15")

    def load_excel(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.join(PROJECT_DIR, "dataset"),
            filetypes=[("Excel Files", "*.xlsx *.xls")],
        )
        if not path:
            return
        try:
            sheets = list_excel_sheets(path)
            self.current_file = path
            self.sheet_cb["values"] = sheets
            self.sheet_var.set(sheets[0])
            self.reload_current_excel()
        except Exception as e:
            messagebox.showerror("Error Input Excel", str(e))

    def reload_current_excel(self):
        if not self.current_file:
            return
        try:
            sh = self.sheet_var.get() or 0
            df, v_det = load_ves_excel(
                self.current_file,
                sheet_name=sh,
                config=self.config_var.get(),
                v_unit=self.vunit_var.get(),
                use_excel_k=True,
            )
            self.df = df
            self.file_label.config(text=f"{os.path.basename(self.current_file)} [{sh}] (V={v_det})", fg="black")
            self.update_table()
            self.plot_sounding()
        except Exception as e:
            messagebox.showerror("Error Membaca Data VES", str(e))

    def update_table(self):
        for r in self.tree.get_children():
            self.tree.delete(r)
        for _, row in self.df.iterrows():
            self.tree.insert("", "end", values=(
                f"{row['AB2']:.2f}", f"{row['MN2']:.2f}", f"{row['I']:.2f}",
                f"{row['V']:.4g}", f"{row['RHOA_OBS']:.3f}",
            ))

    def plot_sounding(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.loglog(self.df["AB2"], self.df["RHOA_OBS"], "ko", label="Observed (Lapangan)")
        ax.set_xlabel("AB/2 (m)")
        ax.set_ylabel("Resistivitas Semu (Ohm.m)")
        ax.set_title(f"Kurva Sounding - {self.config_var.get()}")
        ax.grid(True, which="both", alpha=0.4)
        ax.legend()
        self.canvas.draw()

    def _predict_mlp_n(self, n_layers, arch_key=None):
        ak = arch_key or self._current_arch_key()
        net, meta = self.reg_models[ak][n_layers]
        rhoa_i = interpolate_ves_curve(self.df["AB2"].values, self.df["RHOA_OBS"].values, meta["ab2_ref"])
        x_s = meta["scaler_x"].transform(np.log10(rhoa_i).reshape(1, -1))
        with torch.no_grad():
            pred_s = net(torch.tensor(x_s, dtype=torch.float32)).numpy()
        y_pred = np.power(10.0, meta["scaler_y"].inverse_transform(pred_s)[0])
        return np.clip(y_pred[:n_layers], 1.0, 10000.0).tolist(), np.clip(y_pred[n_layers:], 0.5, 500.0).tolist()

    def run_mlp_initial(self):
        if self.df is None:
            messagebox.showwarning("Peringatan", "Import file Excel data VES terlebih dahulu.")
            return
        sc = self.scenario_var.get()
        nl = 2 if "2 Lapisan" in sc else (4 if "4 Lapisan" in sc else 3)
        ak = self._current_arch_key()
        rho0, h0 = self._predict_mlp_n(nl, ak)
        self.rho_var.set(",".join([f"{v:.2f}" for v in rho0]))
        self.h_var.set(",".join([f"{v:.2f}" for v in h0]))
        messagebox.showinfo(
            f"Prediksi {ak} ({nl} Lapisan)",
            f"Model Awal {nl} Lapisan:\nRho = {[round(v, 2) for v in rho0]} Ohm.m\nTebal = {[round(v, 2) for v in h0]} m",
        )

    def classify_lithology(self, rho_model, thick_model, arch_key=None):
        ak = arch_key or self._current_arch_key()
        clf_net = self.clf_models.get(ak, next(iter(self.clf_models.values()), None))
        tops, bottoms = compute_layer_depths(thick_model)
        results = []
        last_h = float(thick_model[-1]) if len(thick_model) > 0 else 20.0
        for i, r_val in enumerate(rho_model):
            is_hs = i == len(rho_model) - 1
            t_d = tops[i]
            h_d = float(thick_model[i]) if not is_hs else max(20.0, last_h)
            b_d = bottoms[i] if not is_hs else t_d + h_d

            if clf_net is not None and self.clf_meta is not None:
                feat = np.array([[np.log10(max(r_val, 1e-3)), t_d, b_d, h_d, float(i + 1)]])
                feat_s = self.clf_meta["scaler"].transform(feat)
                with torch.no_grad():
                    proba = torch.softmax(clf_net(torch.tensor(feat_s, dtype=torch.float32)), dim=1).numpy()[0]
                cls_idx = int(np.argmax(proba))
                lbl = str(self.clf_meta["label_encoder"].inverse_transform([cls_idx])[0])
                conf = float(proba[cls_idx]) * 100.0
            else:
                lbl, conf = "Pasir", 0.0

            results.append({
                "lapisan": i + 1, "rho": float(r_val),
                "tebal": float(thick_model[i]) if not is_hs else np.nan,
                "top_m": float(t_d), "bottom_m": float(bottoms[i]) if not is_hs else np.nan,
                "plot_bottom_m": float(b_d), "litologi": lbl, "confidence_pct": conf,
                "interpretasi": LITHOLOGY_DESCRIPTIONS.get(lbl, "-"),
            })
        return results

    def run_inversion(self):
        if self.df is None:
            messagebox.showwarning("Peringatan", "Import data Excel terlebih dahulu.")
            return
        try:
            max_iter = int(self.iter_var.get())
            sc = self.scenario_var.get()
            ak = self._current_arch_key()
            targets = [2, 3, 4] if sc.startswith("Bandingkan Semua") else ([2] if "2 Lapisan" in sc else ([3] if "3 Lapisan" in sc else [4]))

            self.results_by_n = {}
            for nl in targets:
                if len(targets) == 1:
                    r0 = [float(x.strip()) for x in self.rho_var.get().split(",") if x.strip()]
                    h0 = [float(x.strip()) for x in self.h_var.get().split(",") if x.strip()]
                    if len(r0) != nl or len(h0) != nl - 1:
                        r0, h0 = self._predict_mlp_n(nl, ak)
                else:
                    r0, h0 = self._predict_mlp_n(nl, ak)

                inv = VESInversion(self.df["AB2"].values, self.df["RHOA_OBS"].values, nl, max_iter=max_iter)
                rho_fin, thick_fin, calc_curve, rms = inv.invert(r0, h0)
                self.results_by_n[nl] = {
                    "rho0": r0, "h0": h0, "rho": rho_fin, "thick": thick_fin,
                    "calc": calc_curve, "rms": rms, "nfev": inv.last_nfev,
                    "lith": self.classify_lithology(rho_fin, thick_fin, ak),
                }

            self.best_n = min(targets, key=lambda n: self.results_by_n[n]["rms"])
            self.write_summary(ak)
            self.plot_inversion()
            messagebox.showinfo("Selesai (Kelompok 3)", f"Model: {MODEL_ARCHITECTURES[ak]}\nSkenario Terbaik: {self.best_n}L (RMS {self.results_by_n[self.best_n]['rms']:.3f}%)")
        except Exception as e:
            messagebox.showerror("Error Inversi", str(e))

    def compare_3_models(self):
        """Membandingkan langsung Model 1, Model 2, dan Model 3 pada data aktif."""
        if self.df is None:
            messagebox.showwarning("Peringatan", "Import data Excel terlebih dahulu.")
            return
        try:
            max_iter = int(self.iter_var.get())
            sc = self.scenario_var.get()
            nl = 2 if "2 Lapisan" in sc else (4 if "4 Lapisan" in sc else 3)

            self.cmp3_results = {}
            self.fig.clear()
            ax1 = self.fig.add_subplot(121)
            ax2 = self.fig.add_subplot(122)
            ax1.loglog(self.df["AB2"], self.df["RHOA_OBS"], "ko", markersize=6, label="Observed", zorder=5)

            all_r = []
            for arch_key in MODEL_ARCHITECTURES.keys():
                r0, h0 = self._predict_mlp_n(nl, arch_key)
                mlp_c = VES1D(r0, h0, self.df["AB2"].values)
                rms_init = float(np.sqrt(np.mean((np.log(self.df["RHOA_OBS"].values) - np.log(np.maximum(mlp_c, 1e-9))) ** 2)) * 100.0)

                inv = VESInversion(self.df["AB2"].values, self.df["RHOA_OBS"].values, nl, max_iter=max_iter)
                rf, hf, cf, rms_ls = inv.invert(r0, h0)
                lith = self.classify_lithology(rf, hf, arch_key)

                self.cmp3_results[arch_key] = {
                    "rms_init": rms_init, "rms_ls": rms_ls, "nfev": inv.last_nfev,
                    "rho": rf, "thick": hf, "calc": cf, "lith": lith,
                }
                ax1.loglog(self.df["AB2"], mlp_c, "--", lw=1.2, color=ARCH_COLORS[arch_key], alpha=0.75, label=f"{arch_key[:7]} Init ({rms_init:.1f}%)")
                ax1.loglog(self.df["AB2"], cf, "-", lw=2.0, color=ARCH_COLORS[arch_key], label=f"{arch_key[:7]}+LS ({rms_ls:.2f}%)")

                zp, rp = [], []
                for it in lith:
                    zp.extend([it["top_m"], it["plot_bottom_m"]])
                    rp.extend([it["rho"], it["rho"]])
                    all_r.append(it["rho"])
                ax2.plot(rp, zp, "-", lw=2.0, color=ARCH_COLORS[arch_key], label=f"{arch_key[:7]} ({rms_ls:.2f}%)")

            ax1.set_title(f"Perbandingan 3 Model PyTorch ({nl} Lapisan)")
            ax1.set_xlabel("AB/2 (m)"); ax1.set_ylabel("Resistivitas Semu (Ohm.m)")
            ax1.grid(True, which="both", alpha=0.35); ax1.legend(fontsize=7.5)

            ax2.set_xscale("log"); ax2.set_xlim(left=max(1.0, min(all_r) * 0.5), right=max(all_r) * 3.0); ax2.invert_yaxis()
            ax2.set_title(f"Overlay Model Lapisan 3 Arsitektur ({nl}L)")
            ax2.set_xlabel("True Resistivity (Ohm.m)"); ax2.set_ylabel("Depth (m)")
            ax2.grid(True, which="both", alpha=0.35); ax2.legend(fontsize=8)
            self.fig.tight_layout(); self.canvas.draw()

            self.summary.delete(1.0, tk.END)
            self.summary.insert(tk.END, f"PERBANDINGAN 3 MODEL ({nl} LAPISAN)\n" + "=" * 38 + "\n")
            best_m = min(self.cmp3_results.keys(), key=lambda k: self.cmp3_results[k]["rms_ls"])
            for k, v in self.cmp3_results.items():
                mk = " [TERBAIK]" if k == best_m else ""
                self.summary.insert(tk.END, f"{MODEL_ARCHITECTURES[k][:24]}{mk}\n")
                self.summary.insert(tk.END, f"  RMS Init MLP : {v['rms_init']:.2f}%\n")
                self.summary.insert(tk.END, f"  RMS Akhir LS : {v['rms_ls']:.3f}% ({v['nfev']} nfev)\n")
                self.summary.insert(tk.END, "-" * 38 + "\n")
            messagebox.showinfo("Perbandingan 3 Model", f"Model paling sesuai pada {nl} Lapisan:\n{MODEL_ARCHITECTURES[best_m]} (RMS {self.cmp3_results[best_m]['rms_ls']:.3f}%)")
        except Exception as e:
            messagebox.showerror("Error Perbandingan 3 Model", str(e))

    def write_summary(self, arch_key):
        self.summary.delete(1.0, tk.END)
        self.summary.insert(tk.END, f"MODEL: {MODEL_ARCHITECTURES[arch_key][:30]}\n")
        self.summary.insert(tk.END, "=" * 38 + "\n")
        for nl, res in self.results_by_n.items():
            mark = " [TERBAIK]" if nl == self.best_n else ""
            self.summary.insert(tk.END, f"{nl} Lapisan{mark}: RMS={res['rms']:.3f}% ({res['nfev']} nfev)\n")

        best = self.results_by_n[self.best_n]
        self.summary.insert(tk.END, f"\nDETAIL TERBAIK ({self.best_n} LAPISAN)\n" + "=" * 38 + "\n")
        for item in best["lith"]:
            self.summary.insert(tk.END, f"Lapisan {item['lapisan']}\n")
            self.summary.insert(tk.END, f"  Rho      : {item['rho']:.2f} Ohm.m\n")
            if np.isnan(item["tebal"]):
                self.summary.insert(tk.END, f"  Tebal    : Half Space (> {item['top_m']:.2f} m)\n")
            else:
                self.summary.insert(tk.END, f"  Tebal    : {item['tebal']:.2f} m ({item['top_m']:.2f}-{item['bottom_m']:.2f} m)\n")
            self.summary.insert(tk.END, f"  Litologi : {item['litologi']} ({item['confidence_pct']:.1f}%)\n")
            self.summary.insert(tk.END, "-" * 38 + "\n")

    def plot_inversion(self):
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax1.loglog(self.df["AB2"], self.df["RHOA_OBS"], "ko", markersize=6, label="Observed", zorder=5)
        for nl, res in self.results_by_n.items():
            ax1.loglog(self.df["AB2"], res["calc"], "-", lw=2.0, color=SCENARIO_COLORS[nl], label=f"{nl} Lapisan (RMS {res['rms']:.2f}%)")
        ax1.set_xlabel("AB/2 (m)"); ax1.set_ylabel("Resistivitas Semu (Ohm.m)")
        ax1.set_title("Overlay Kurva Inversi (2, 3, & 4 Lapisan)")
        ax1.grid(True, which="both", alpha=0.35); ax1.legend(fontsize=8)

        ax2 = self.fig.add_subplot(122)
        all_r = []
        for nl, res in self.results_by_n.items():
            z, r = [], []
            for item in res["lith"]:
                z.extend([item["top_m"], item["plot_bottom_m"]])
                r.extend([item["rho"], item["rho"]])
                all_r.append(item["rho"])
                if nl == self.best_n:
                    ax2.axhspan(item["top_m"], item["plot_bottom_m"], color=LITH_COLORS.get(item["litologi"], "#E0E0E0"), alpha=0.25)
                    ax2.text(item["rho"] * 1.05, 0.5 * (item["top_m"] + item["plot_bottom_m"]), f"L{item['lapisan']}: {item['litologi']}", fontsize=8, va="center", fontweight="bold")
            ax2.plot(r, z, lw=2.2 if nl == self.best_n else 1.5, linestyle="-" if nl == self.best_n else "--", color=SCENARIO_COLORS[nl], label=f"Model {nl} Lapisan")
        ax2.set_xscale("log"); ax2.set_xlim(left=max(1.0, min(all_r) * 0.5), right=max(all_r) * 4.5); ax2.invert_yaxis()
        ax2.set_xlabel("True Resistivity (Ohm.m)"); ax2.set_ylabel("Depth (m)")
        ax2.set_title(f"Overlay Model Lapisan (Fokus Terbaik: {self.best_n}L)")
        ax2.grid(True, which="both", alpha=0.35); ax2.legend(fontsize=8)
        self.fig.tight_layout(); self.canvas.draw()

    def save_excel(self):
        if self.df is None or not self.results_by_n:
            messagebox.showwarning("Peringatan", "Jalankan inversi (tombol 2) terlebih dahulu sebelum menyimpan.")
            return
        default_out = os.path.join(self.results_dir, "hasil_inversi.xlsx")
        path = filedialog.asksaveasfilename(
            initialdir=self.results_dir, initialfile="hasil_inversi.xlsx",
            defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")],
        )
        if not path:
            return
        try:
            best = self.results_by_n[self.best_n]
            df_comp = pd.DataFrame([
                {"SKENARIO_LAPISAN": nl, "RMS_ERROR_PCT": round(res["rms"], 4), "NFEV": res["nfev"],
                 "RHO_HASIL": ", ".join([f"{v:.2f}" for v in res["rho"]]), "TEBAL_HASIL": ", ".join([f"{v:.2f}" for v in res["thick"]])}
                for nl, res in self.results_by_n.items()
            ])
            df_model = pd.DataFrame([
                {"LAPISAN": x["lapisan"], "RHO_TRUE_OHMM": round(x["rho"], 4),
                 "TEBAL_M": round(x["tebal"], 4) if not np.isnan(x["tebal"]) else np.nan,
                 "TOP_DEPTH_M": round(x["top_m"], 4), "BOTTOM_DEPTH_M": round(x["bottom_m"], 4) if not np.isnan(x["bottom_m"]) else np.nan}
                for x in best["lith"]
            ])
            curve_dict = {"AB2": self.df["AB2"], "RHOA_OBS": self.df["RHOA_OBS"]}
            for nl, res in self.results_by_n.items():
                curve_dict[f"RHOA_CAL_{nl}L"] = res["calc"]
            df_curve = pd.DataFrame(curve_dict)
            df_lith = pd.DataFrame([
                {"LAPISAN": x["lapisan"], "RHO_OHMM": round(x["rho"], 4),
                 "KEDALAMAN_M": f"{x['top_m']:.2f} - {x['bottom_m']:.2f}" if not np.isnan(x["bottom_m"]) else f"> {x['top_m']:.2f} (Half-Space)",
                 "LITOLOGI_INDIKATIF": x["litologi"], "PROBABILITAS_PCT": round(x["confidence_pct"], 2), "INTERPRETASI": x["interpretasi"]}
                for x in best["lith"]
            ])
            for target_p in {os.path.abspath(path), os.path.abspath(default_out)}:
                with pd.ExcelWriter(target_p) as writer:
                    self.df.to_excel(writer, sheet_name="DATA", index=False)
                    df_comp.to_excel(writer, sheet_name="PERBANDINGAN", index=False)
                    df_model.to_excel(writer, sheet_name="MODEL", index=False)
                    df_curve.to_excel(writer, sheet_name="KURVA", index=False)
                    df_lith.to_excel(writer, sheet_name="LITOLOGI", index=False)
            messagebox.showinfo("Sukses", f"Hasil inversi disimpan ke:\n{path}")
        except Exception as e:
            messagebox.showerror("Error Simpan Excel", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = VESMLPApp(root)
    root.mainloop()
