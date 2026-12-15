"""
web_app_ves_mlp.py
------------------
Aplikasi Web Interaktif (Streamlit) Pengolahan Data VES 1D
Menggunakan Integrasi 3 Pilihan Model PyTorch MLP & Least Squares
dengan Multi-Skenario Model (2, 3, dan 4 Lapisan) + Overlay Perbandingan.

Kelompok 3 — Program Studi Teknik Geofisika ITERA
Jalankan secara lokal:
    py -3.10 -m streamlit run web_app_ves_mlp.py
"""

import io
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import streamlit as st

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(SCRIPT_DIR, "training")):
    PROJECT_DIR = SCRIPT_DIR
elif os.path.isdir(os.path.join(SCRIPT_DIR, "Coding", "PROJECT_VES_MLP", "training")):
    PROJECT_DIR = os.path.join(SCRIPT_DIR, "Coding", "PROJECT_VES_MLP")
else:
    PROJECT_DIR = SCRIPT_DIR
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

st.set_page_config(
    page_title="VES 1D 3-Model PyTorch MLP + LS | Kelompok 3 ITERA",
    layout="wide",
)

st.title("Pengolahan Data VES 1D: Integrasi 3 Arsitektur PyTorch MLP & Least Squares")
st.caption(
    "Kelompok 3 — Teknik Geofisika ITERA | Pemilihan Model (Baseline MLP, Deep BN-MLP, Residual MLP), "
    "Skenario 2/3/4 Lapisan, Overlay Perbandingan & Klasifikasi Litologi"
)


@st.cache_resource
def load_all_pytorch_models():
    models_dir = os.path.join(PROJECT_DIR, "models")
    scalers_reg = {}
    for nl in LAYER_SCENARIOS:
        sc_p = os.path.join(models_dir, f"scaler_ves_{nl}layer.joblib")
        if os.path.exists(sc_p):
            scalers_reg[nl] = joblib.load(sc_p)

    reg_models = {}
    for arch_key in MODEL_ARCHITECTURES.keys():
        reg_models[arch_key] = {}
        for nl in LAYER_SCENARIOS:
            ckpt_p = os.path.join(models_dir, f"mlp_regressor_{arch_key}_{nl}layer.pt")
            if os.path.exists(ckpt_p) and nl in scalers_reg:
                ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                net = build_torch_regressor(
                    ckpt["in_dim"],
                    ckpt["out_dim"],
                    dropout_p=ckpt.get("dropout_p", 0.10),
                    arch_name=arch_key,
                )
                net.load_state_dict(ckpt["model_state_dict"])
                net.eval()
                reg_models[arch_key][nl] = (net, scalers_reg[nl], ckpt)

    clf_sc = os.path.join(models_dir, "scaler_lithology.joblib")
    clf_meta = joblib.load(clf_sc) if os.path.exists(clf_sc) else None
    clf_models = {}
    for arch_key in MODEL_ARCHITECTURES.keys():
        ckpt_c_p = os.path.join(models_dir, f"mlp_classifier_{arch_key}.pt")
        if os.path.exists(ckpt_c_p) and clf_meta is not None:
            ckpt_c = torch.load(ckpt_c_p, map_location="cpu", weights_only=False)
            net_c = build_torch_classifier(
                ckpt_c["in_dim"],
                ckpt_c["num_classes"],
                dropout_p=ckpt_c.get("dropout_p", 0.20),
                arch_name=arch_key,
            )
            net_c.load_state_dict(ckpt_c["model_state_dict"])
            net_c.eval()
            clf_models[arch_key] = net_c

    return reg_models, clf_models, clf_meta


def predict_mlp_initial(net, meta, ab2_obs, rhoa_obs, n_layers):
    rhoa_interp = interpolate_ves_curve(ab2_obs, rhoa_obs, meta["ab2_ref"])
    x_s = meta["scaler_x"].transform(np.log10(rhoa_interp).reshape(1, -1))
    with torch.no_grad():
        pred_s = net(torch.tensor(x_s, dtype=torch.float32)).numpy()
    y_pred_log = meta["scaler_y"].inverse_transform(pred_s)[0]
    y_pred = np.power(10.0, y_pred_log)
    rho_init = np.clip(y_pred[:n_layers], 1.0, 10000.0)
    h_init = np.clip(y_pred[n_layers:], 0.5, 500.0)
    return rho_init.tolist(), h_init.tolist()


def classify_layers(clf_net, clf_meta, rho_fin, thick_fin):
    tops, bottoms = compute_layer_depths(thick_fin)
    rows = []
    last_h = float(thick_fin[-1]) if len(thick_fin) > 0 else 20.0
    for i, r_val in enumerate(rho_fin):
        is_hs = i == len(rho_fin) - 1
        t_d = tops[i]
        h_d = float(thick_fin[i]) if not is_hs else max(20.0, last_h)
        b_d = bottoms[i] if not is_hs else t_d + h_d

        if clf_net is not None and clf_meta is not None:
            feat = np.array([[np.log10(max(r_val, 1e-3)), t_d, b_d, h_d, float(i + 1)]])
            feat_s = clf_meta["scaler"].transform(feat)
            with torch.no_grad():
                logits = clf_net(torch.tensor(feat_s, dtype=torch.float32))
                proba = torch.softmax(logits, dim=1).numpy()[0]
            cls_idx = int(np.argmax(proba))
            lbl = str(clf_meta["label_encoder"].inverse_transform([cls_idx])[0])
            conf = float(proba[cls_idx]) * 100.0
        else:
            lbl, conf = "Pasir", 0.0

        rows.append({
            "Lapisan": i + 1,
            "Resistivitas (Ohm.m)": round(float(r_val), 2),
            "Ketebalan (m)": round(float(thick_fin[i]), 2) if not is_hs else np.nan,
            "Top (m)": round(float(t_d), 2),
            "Bottom (m)": round(float(bottoms[i]), 2) if not is_hs else np.nan,
            "Plot_Bot": float(b_d),
            "Litologi Indikatif": lbl,
            "Probabilitas (%)": round(conf, 1),
            "Interpretasi": LITHOLOGY_DESCRIPTIONS.get(lbl, "-"),
        })
    return rows


reg_models, clf_models, clf_meta = load_all_pytorch_models()
available_archs = [k for k, v in reg_models.items() if len(v) == len(LAYER_SCENARIOS)]
if not available_archs:
    st.error("Model PyTorch belum ditemukan di folder models/. Jalankan training/train_regressor.py & train_classifier.py.")
    st.stop()

# Tentukan model terbaik default dari metrics_regressor.json bila ada
best_default_arch = available_archs[0]
mreg_json_path = os.path.join(PROJECT_DIR, "models", "metrics_regressor.json")
if os.path.exists(mreg_json_path):
    with open(mreg_json_path, encoding="utf-8") as f:
        best_default_arch = json.load(f).get("best_architecture", best_default_arch)

dataset_dir = os.path.join(PROJECT_DIR, "dataset")
tubes_data_set = os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", "Data Set"))
preset_files = {}
for folder_p in [dataset_dir, tubes_data_set]:
    if os.path.isdir(folder_p):
        for fn in sorted(os.listdir(folder_p)):
            if fn.lower().endswith((".xlsx", ".xls")):
                preset_files[fn] = os.path.join(folder_p, fn)

with st.sidebar:
    st.header("1. Sumber Data VES")
    src_mode = st.radio("Pilih Sumber Data", ["Pilih dari Dataset Lapangan", "Upload File Excel (.xlsx)"])
    excel_source = None
    if src_mode == "Upload File Excel (.xlsx)":
        uploaded = st.file_uploader("Upload Excel (AB2, MN2, I, V)", type=["xlsx", "xls"])
        if uploaded is not None:
            excel_source = uploaded
    else:
        if preset_files:
            sel_name = st.selectbox("Pilih File Data Lapangan", list(preset_files.keys()))
            excel_source = preset_files[sel_name]

    sheet_choice = 0
    if excel_source is not None:
        sheets = list_excel_sheets(excel_source)
        sheet_choice = st.selectbox("Pilih Sheet Excel", sheets)

    st.header("2. Pilih Model Deep Learning & Lapisan")
    arch_choice = st.selectbox(
        "Pilihan Arsitektur Model PyTorch",
        available_archs,
        index=available_archs.index(best_default_arch) if best_default_arch in available_archs else 0,
        format_func=lambda k: MODEL_ARCHITECTURES[k],
    )
    scenario_mode = st.selectbox(
        "Skenario Jumlah Lapisan",
        [
            "Bandingkan Semua (2, 3, & 4 Lapisan)",
            "2 Lapisan (PyTorch MLP + LS)",
            "3 Lapisan (PyTorch MLP + LS)",
            "4 Lapisan (PyTorch MLP + LS)",
        ],
    )

    st.header("3. Konfigurasi Elektroda & Inversi")
    config = st.selectbox("Konfigurasi Elektroda", ["Schlumberger", "Wenner", "Dipole-Dipole", "Pole-Dipole", "Pole-Pole"])
    v_unit_opt = st.selectbox("Satuan Tegangan (V)", ["auto", "mV", "V"])
    use_excel_k = st.checkbox("Gunakan kolom faktor geometri K dari Excel", value=True)
    init_mode = st.radio("Inisialisasi Model Awal", ["Otomatis via PyTorch MLP", "Input Manual"])
    max_iter = st.slider("Maksimum Iterasi Least Squares", 50, 1000, 300, step=50)

    manual_rho, manual_h = None, None
    if init_mode == "Input Manual":
        if "2 Lapisan" in scenario_mode:
            def_r, def_h = "100,40", "8"
        elif "4 Lapisan" in scenario_mode:
            def_r, def_h = "100,60,150,30", "3,8,20"
        else:
            def_r, def_h = "100,200,30", "5,15"
        manual_rho_str = st.text_input("Rho Awal (Ohm.m)", def_r)
        manual_h_str = st.text_input("Tebal Awal (m)", def_h)
        manual_rho = [float(x.strip()) for x in manual_rho_str.split(",") if x.strip()]
        manual_h = [float(x.strip()) for x in manual_h_str.split(",") if x.strip()]

if excel_source is None:
    st.info("Silakan pilih file data lapangan atau upload berkas Excel pada sidebar.")
    st.stop()

try:
    df, v_detected = load_ves_excel(
        excel_source, sheet_name=sheet_choice, config=config, v_unit=v_unit_opt, use_excel_k=use_excel_k
    )
except Exception as e:
    st.error(f"Gagal memproses file Excel: {e}")
    st.stop()

tab_inv, tab_cmp3, tab_eval = st.tabs([
    "Inversi & Overlay Lapisan (2/3/4L)",
    "Bandingkan 3 Arsitektur Model pada Data Ini",
    "Evaluasi & Analisis 3 Model (Train/Val/Test + 4 Optimizer)",
])

with tab_inv:
    if scenario_mode.startswith("Bandingkan Semua"):
        target_scenarios = [2, 3, 4]
    elif "2 Lapisan" in scenario_mode:
        target_scenarios = [2]
    elif "3 Lapisan" in scenario_mode:
        target_scenarios = [3]
    else:
        target_scenarios = [4]

    clf_active = clf_models.get(arch_choice, next(iter(clf_models.values()), None))
    results_by_n = {}

    for nl in target_scenarios:
        net, meta, _ = reg_models[arch_choice][nl]
        if init_mode == "Otomatis via PyTorch MLP":
            rho0, thick0 = predict_mlp_initial(net, meta, df["AB2"].values, df["RHOA_OBS"].values, nl)
        else:
            if len(target_scenarios) == 1 and manual_rho is not None and len(manual_rho) == nl and len(manual_h) == nl - 1:
                rho0, thick0 = manual_rho, manual_h
            else:
                rho0, thick0 = predict_mlp_initial(net, meta, df["AB2"].values, df["RHOA_OBS"].values, nl)

        inv = VESInversion(df["AB2"].values, df["RHOA_OBS"].values, nl, max_iter=max_iter)
        rho_fin, thick_fin, calc_curve, rms = inv.invert(rho0, thick0)
        lith_rows = classify_layers(clf_active, clf_meta, rho_fin, thick_fin)
        results_by_n[nl] = {
            "n_layers": nl,
            "rho_init": rho0,
            "thick_init": thick0,
            "rho_fin": rho_fin,
            "thick_fin": thick_fin,
            "calc_curve": calc_curve,
            "rms": rms,
            "nfev": inv.last_nfev,
            "lith_rows": lith_rows,
        }

    st.info(f"**Model Aktif:** {MODEL_ARCHITECTURES[arch_choice]}")
    col_tbl, col_sum = st.columns([1.0, 1.3])
    with col_tbl:
        st.subheader(f"Data Pengukuran ({len(df)} titik | Satuan V: {v_detected})")
        st.dataframe(df, width="stretch", height=270)

    with col_sum:
        st.subheader("Perbandingan Skenario Jumlah Lapisan (2, 3, 4 Lapisan)")
        comp_rows = []
        for nl in target_scenarios:
            res = results_by_n[nl]
            comp_rows.append({
                "Skenario": f"{nl} Lapisan",
                "RMS Error (%)": round(res["rms"], 3),
                "Evaluasi (nfev)": res["nfev"],
                "Rho Awal MLP (Ohm.m)": ", ".join([f"{v:.1f}" for v in res["rho_init"]]),
                "Tebal Awal MLP (m)": ", ".join([f"{v:.1f}" for v in res["thick_init"]]),
                "Rho Hasil LS (Ohm.m)": ", ".join([f"{v:.1f}" for v in res["rho_fin"]]),
                "Tebal Hasil LS (m)": ", ".join([f"{v:.1f}" for v in res["thick_fin"]]),
            })
        df_comp = pd.DataFrame(comp_rows)
        st.dataframe(df_comp, width="stretch")

        best_nl = min(target_scenarios, key=lambda n: results_by_n[n]["rms"])
        st.success(
            f"Skenario dengan kecocokan kurva terbaik pada **{MODEL_ARCHITECTURES[arch_choice]}**: "
            f"**{best_nl} Lapisan** (RMS Error = **{results_by_n[best_nl]['rms']:.3f}%**, "
            f"{results_by_n[best_nl]['nfev']} evaluasi fungsi)."
        )

    st.subheader("Visualisasi Overlay Kurva Inversi & Profil Lapisan")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    ax1.loglog(df["AB2"], df["RHOA_OBS"], "ko", markersize=6.5, label="Observed (Lapangan)", zorder=5)
    for nl in target_scenarios:
        res = results_by_n[nl]
        ax1.loglog(
            df["AB2"], res["calc_curve"], "-", lw=2.2, color=SCENARIO_COLORS[nl],
            label=f"Calculated {nl} Lapisan (RMS: {res['rms']:.2f}%)",
        )
        if len(target_scenarios) == 1:
            ax1.loglog(
                df["AB2"], VES1D(res["rho_init"], res["thick_init"], df["AB2"].values),
                "--", lw=1.4, color="#757575", label=f"Initial MLP {nl} Lapisan",
            )
    ax1.set_xlabel("AB/2 (m)")
    ax1.set_ylabel("Resistivitas Semu (Ohm.m)")
    ax1.set_title("Overlay Kurva Sounding Observed vs Calculated")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend()

    all_r = []
    for nl in target_scenarios:
        res = results_by_n[nl]
        z_p, r_p = [], []
        for row in res["lith_rows"]:
            z_p.extend([row["Top (m)"], row["Plot_Bot"]])
            r_p.extend([row["Resistivitas (Ohm.m)"], row["Resistivitas (Ohm.m)"]])
            all_r.append(row["Resistivitas (Ohm.m)"])
            if len(target_scenarios) == 1:
                ax2.axhspan(row["Top (m)"], row["Plot_Bot"], color=LITH_COLORS.get(row["Litologi Indikatif"], "#E0E0E0"), alpha=0.35)
                ax2.text(
                    row["Resistivitas (Ohm.m)"] * 1.05, 0.5 * (row["Top (m)"] + row["Plot_Bot"]),
                    f"L{row['Lapisan']}: {row['Litologi Indikatif']}", fontsize=8.5, va="center", fontweight="bold",
                )
        ax2.plot(
            r_p, z_p, linestyle="-" if nl == best_nl else "--",
            lw=2.3 if nl == best_nl else 1.7, color=SCENARIO_COLORS[nl], label=f"Model {nl} Lapisan",
        )
    ax2.set_xscale("log")
    ax2.set_xlim(left=max(1.0, min(all_r) * 0.5), right=max(all_r) * 3.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("True Resistivity (Ohm.m)")
    ax2.set_ylabel("Depth (m)")
    ax2.set_title("Overlay Model Resistivitas vs Kedalaman")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend()
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Detail Parameter Lapisan, Kedalaman & Klasifikasi Litologi Indikatif")
    detail_nl = st.selectbox(
        "Tampilkan Detail Tabel Litologi untuk Skenario:",
        target_scenarios,
        index=target_scenarios.index(best_nl),
        format_func=lambda x: f"{x} Lapisan (RMS: {results_by_n[x]['rms']:.3f}%)",
    )
    df_detail = pd.DataFrame(results_by_n[detail_nl]["lith_rows"]).drop(columns=["Plot_Bot"])
    st.dataframe(df_detail, width="stretch")
    st.warning(
        "Catatan Ilmiah: Prediksi litologi dihasilkan oleh PyTorch MLP Classifier yang dilatih pada skenario "
        "dataset sintetis sehingga bersifat indikatif dan memerlukan validasi geologi atau data pemboran lokal."
    )

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="DATA", index=False)
        df_comp.to_excel(writer, sheet_name="PERBANDINGAN", index=False)
        df_detail[["Lapisan", "Resistivitas (Ohm.m)", "Ketebalan (m)", "Top (m)", "Bottom (m)"]].to_excel(
            writer, sheet_name="MODEL", index=False
        )
        curve_dict = {"AB2": df["AB2"], "RHOA_OBS": df["RHOA_OBS"]}
        for nl in target_scenarios:
            curve_dict[f"RHOA_CAL_{nl}L"] = results_by_n[nl]["calc_curve"]
        pd.DataFrame(curve_dict).to_excel(writer, sheet_name="KURVA", index=False)
        df_detail[
            ["Lapisan", "Resistivitas (Ohm.m)", "Top (m)", "Bottom (m)", "Litologi Indikatif", "Probabilitas (%)", "Interpretasi"]
        ].to_excel(writer, sheet_name="LITOLOGI", index=False)

    st.download_button(
        label=f"Download Hasil Inversi ({arch_choice} | {detail_nl} Lapisan) (.xlsx)",
        data=buf.getvalue(),
        file_name=f"hasil_inversi_kelompok03_{arch_choice}_{detail_nl}L.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab_cmp3:
    st.subheader("Perbandingan Langsung 3 Model Deep Learning pada Data Pengukuran Aktif")
    cmp_nl = st.radio("Pilih Skenario Jumlah Lapisan yang Dibandingkan:", [2, 3, 4], index=1, horizontal=True)
    cmp_rows_m = []
    fig_m, (ax_m1, ax_m2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax_m1.loglog(df["AB2"], df["RHOA_OBS"], "ko", markersize=6.5, label="Observed", zorder=5)

    for arch_key in available_archs:
        net, meta, _ = reg_models[arch_key][cmp_nl]
        r0, h0 = predict_mlp_initial(net, meta, df["AB2"].values, df["RHOA_OBS"].values, cmp_nl)
        mlp_curve = VES1D(r0, h0, df["AB2"].values)
        rms_mlp_only = float(np.sqrt(np.mean((np.log(df["RHOA_OBS"].values) - np.log(np.maximum(mlp_curve, 1e-9))) ** 2)) * 100.0)

        inv_m = VESInversion(df["AB2"].values, df["RHOA_OBS"].values, cmp_nl, max_iter=max_iter)
        rf, hf, cf, rms_ls = inv_m.invert(r0, h0)

        ax_m1.loglog(df["AB2"], mlp_curve, "--", lw=1.4, color=ARCH_COLORS[arch_key], alpha=0.8,
                     label=f"{arch_key[:7]} Initial MLP (RMS {rms_mlp_only:.1f}%)")
        ax_m1.loglog(df["AB2"], cf, "-", lw=2.2, color=ARCH_COLORS[arch_key],
                     label=f"{arch_key[:7]} + LS (RMS {rms_ls:.2f}%)")

        tops, bots = compute_layer_depths(hf)
        zp, rp = [], []
        for idx_l, rv in enumerate(rf):
            t_d = tops[idx_l]
            b_d = bots[idx_l] if idx_l < len(rf) - 1 else t_d + max(20.0, float(hf[-1]))
            zp.extend([t_d, b_d])
            rp.extend([rv, rv])
        ax_m2.plot(rp, zp, "-", lw=2.1, color=ARCH_COLORS[arch_key], label=f"{MODEL_ARCHITECTURES[arch_key]} (RMS {rms_ls:.2f}%)")

        cmp_rows_m.append({
            "Model Deep Learning": MODEL_ARCHITECTURES[arch_key],
            "RMS Initial MLP (%)": round(rms_mlp_only, 2),
            "RMS Setelah LS (%)": round(rms_ls, 3),
            "Evaluasi LS (nfev)": inv_m.last_nfev,
            "Rho Awal MLP": ", ".join([f"{v:.1f}" for v in r0]),
            "Rho Akhir LS": ", ".join([f"{v:.1f}" for v in rf]),
            "Tebal Akhir LS": ", ".join([f"{v:.1f}" for v in hf]),
        })

    ax_m1.set_title(f"Kurva Initial MLP (Putus-Putus) & Setelah LS (Solid) — {cmp_nl} Lapisan")
    ax_m1.set_xlabel("AB/2 (m)"); ax_m1.set_ylabel("Resistivitas Semu (Ohm.m)")
    ax_m1.grid(True, which="both", alpha=0.35); ax_m1.legend(fontsize=7.5)

    ax_m2.set_xscale("log"); ax_m2.invert_yaxis()
    ax_m2.set_title(f"Overlay Model Lapisan dari 3 Arsitektur ({cmp_nl} Lapisan)")
    ax_m2.set_xlabel("True Resistivity (Ohm.m)"); ax_m2.set_ylabel("Depth (m)")
    ax_m2.grid(True, which="both", alpha=0.35); ax_m2.legend(fontsize=8)
    fig_m.tight_layout()
    st.pyplot(fig_m)
    st.dataframe(pd.DataFrame(cmp_rows_m), width="stretch")

with tab_eval:
    st.subheader("Analisis & Perbandingan Kuantitatif 3 Model (Train / Validation / Test + 4 Optimizer)")
    models_dir = os.path.join(PROJECT_DIR, "models")
    mreg_p = os.path.join(models_dir, "metrics_regressor.json")
    mclf_p = os.path.join(models_dir, "metrics_classifier.json")
    mopt_p = os.path.join(models_dir, "optimizer_comparison.json")

    if os.path.exists(mreg_p):
        with open(mreg_p, encoding="utf-8") as f:
            mr = json.load(f)
        st.markdown(f"**1. Ringkasan 3 Arsitektur PyTorch MLP Regressor (Rekomendasi Terbaik: `{MODEL_ARCHITECTURES.get(mr.get('best_architecture', ''), '')}`)**")
        if "summary" in mr:
            sum_rows = [
                {
                    "Arsitektur Model": MODEL_ARCHITECTURES[k],
                    "Jumlah Parameter (3L)": v["n_params_3layer"],
                    "Rata-rata Test MAE (log10)": v["avg_test_mae"],
                    "Rata-rata Test R2 (log10)": v["avg_test_r2"],
                }
                for k, v in mr["summary"].items()
            ]
            st.dataframe(pd.DataFrame(sum_rows), width="stretch")

        reg_tbl = []
        for arch_k, sc_dict in mr.get("models", {}).items():
            for sc_name, info in sc_dict.items():
                for sp in ["train", "val", "test"]:
                    reg_tbl.append({
                        "Model": MODEL_ARCHITECTURES[arch_k],
                        "Skenario": sc_name,
                        "Partisi": sp.upper(),
                        "MAE (log10)": info[sp]["mae_log10"],
                        "RMSE (log10)": info[sp]["rmse_log10"],
                        "Mean R2 (log10)": info[sp]["mean_r2_log10"],
                    })
        if reg_tbl:
            st.dataframe(pd.DataFrame(reg_tbl), width="stretch")

    if os.path.exists(mclf_p):
        with open(mclf_p, encoding="utf-8") as f:
            mc = json.load(f)
        st.markdown(f"**2. Evaluasi 3 Arsitektur MLP Classifier (Terbaik: `{MODEL_ARCHITECTURES.get(mc.get('best_architecture', ''), '')}`)**")
        clf_tbl = []
        for arch_k, minfo in mc.get("models", {}).items():
            for sp, info in minfo["splits"].items():
                clf_tbl.append({
                    "Model": MODEL_ARCHITECTURES[arch_k],
                    "Parameter": minfo["n_params"],
                    "Partisi": sp.upper(),
                    "Accuracy (%)": round(info["accuracy"] * 100.0, 2),
                    "F1-Score (wt)": info["f1_weighted"],
                })
        if clf_tbl:
            st.dataframe(pd.DataFrame(clf_tbl), width="stretch")

    if os.path.exists(mopt_p):
        with open(mopt_p, encoding="utf-8") as f:
            mo = json.load(f)
        st.markdown(f"**3. Perbandingan 4 Optimizer pada `{mo.get('architecture', '')}` (3 Lapisan)**")
        st.dataframe(pd.DataFrame([{"Optimizer": k, **v} for k, v in mo["results"].items()]), width="stretch")
