"""
generate_dataset.py
-------------------
Pembangkit dataset sintetis VES 1D Multi-Skenario (2, 3, dan 4 Lapisan)
menggunakan forward modelling VES1D() dan skenario litologi bawah permukaan,
serta Exploratory Data Analysis (EDA) gabungan dengan data pengukuran lapangan.

Kelompok 3 — Teknik Geofisika ITERA

Menghasilkan:
1. dataset/ves_synthetic_2layer.csv  (6.000 sounding -> rho1, rho2, h1)
2. dataset/ves_synthetic_3layer.csv  (6.000 sounding -> rho1, rho2, rho3, h1, h2)
3. dataset/ves_synthetic_4layer.csv  (6.000 sounding -> rho1, rho2, rho3, rho4, h1, h2, h3)
4. dataset/lithology_synthetic.csv   (54.000 baris lapisan gabungan 2L+3L+4L, sounding_id unik)
5. dataset/eda_summary.json          (ringkasan EDA data sintetis & data lapangan)
"""

import os
import sys
import json
import shutil
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ves_core import (
    VES1D,
    AB2_REF,
    LAYER_SCENARIOS,
    LITHOLOGY_CLASSES,
    list_excel_sheets,
    load_ves_excel,
)

# Definisi skenario geologi sintetis (rentang resistivitas khas dalam Ohm.m)
LITHOLOGY_SCENARIOS = {
    "Lempung":          (3.0, 15.0),
    "Lempung Pasiran":  (15.0, 40.0),
    "Pasir":            (40.0, 120.0),
    "Kerikil":          (120.0, 320.0),
    "Batuan Lapuk":     (180.0, 500.0),
    "Batuan Kompak":    (500.0, 2500.0),
}


def sample_layer_lithology_and_rho(rng, layer_idx, n_layers, top_depth):
    """Memilih skenario litologi dan nilai resistivitas secara log-uniform berdasarkan kedalaman."""
    if layer_idx == 1:
        candidates = ["Lempung", "Lempung Pasiran", "Pasir", "Kerikil", "Batuan Lapuk"]
        probs = [0.22, 0.24, 0.26, 0.16, 0.12]
    elif layer_idx < n_layers:
        candidates = LITHOLOGY_CLASSES
        probs = [0.16, 0.18, 0.20, 0.16, 0.18, 0.12]
    else:
        # Lapisan dasar (half-space)
        candidates = ["Lempung", "Lempung Pasiran", "Pasir", "Kerikil", "Batuan Lapuk", "Batuan Kompak"]
        probs = [0.10, 0.12, 0.18, 0.14, 0.22, 0.24]

    lith = str(rng.choice(candidates, p=probs))
    r_min, r_max = LITHOLOGY_SCENARIOS[lith]

    if lith == "Kerikil" and top_depth > 25.0 and rng.random() < 0.5:
        lith = "Batuan Lapuk"
        r_min, r_max = LITHOLOGY_SCENARIOS[lith]

    rho = float(np.exp(rng.uniform(np.log(r_min), np.log(r_max))))
    return lith, rho


def generate_scenario(rng, n_layers, n_soundings, start_sid):
    """Membangkitkan n_soundings kurva sounding sintetis untuk skenario n_layers (2, 3, atau 4)."""
    ab2_cols = [f"AB2_{val:g}m" for val in AB2_REF]
    ves_rows = []
    lith_rows = []

    sid = start_sid
    count = 0
    attempts = 0
    # Rentang ketebalan tergantung kedalaman posisi lapisan
    thick_ranges = [
        (1.0, 18.0),   # h1
        (2.0, 35.0),   # h2
        (5.0, 60.0),   # h3
    ]

    while count < n_soundings and attempts < n_soundings * 4:
        attempts += 1
        thicks = [
            float(np.exp(rng.uniform(np.log(thick_ranges[i][0]), np.log(thick_ranges[i][1]))))
            for i in range(n_layers - 1)
        ]

        liths, rhos = [], []
        top_d = 0.0
        for li in range(1, n_layers + 1):
            lbl, r_val = sample_layer_lithology_and_rho(rng, li, n_layers, top_d)
            liths.append(lbl)
            rhos.append(r_val)
            if li <= n_layers - 1:
                top_d += thicks[li - 1]

        rho_app = VES1D(rhos, thicks, AB2_REF)
        if not np.all(np.isfinite(rho_app)) or np.any(rho_app <= 0.5):
            continue

        # Tambahkan noise pengukuran realistis (0% - 2.5%)
        noise_level = rng.uniform(0.0, 0.025)
        if noise_level > 0:
            rho_app_noisy = np.maximum(
                rho_app * (1.0 + rng.normal(0.0, noise_level, size=len(rho_app))),
                0.5,
            )
        else:
            rho_app_noisy = rho_app

        sid += 1
        count += 1
        row_v = {"sounding_id": sid, "n_layers": n_layers}
        for col_name, val in zip(ab2_cols, rho_app_noisy):
            row_v[col_name] = round(float(val), 4)
        for i, r_val in enumerate(rhos, start=1):
            row_v[f"rho{i}"] = round(r_val, 4)
        for i, h_val in enumerate(thicks, start=1):
            row_v[f"h{i}"] = round(h_val, 4)
        ves_rows.append(row_v)

        cur_top = 0.0
        for i in range(n_layers):
            is_hs = int(i == n_layers - 1)
            if not is_hs:
                h_i = thicks[i]
                bot_i = cur_top + h_i
            else:
                h_i = 30.0
                bot_i = cur_top + h_i
            lith_rows.append({
                "sounding_id": sid,
                "n_layers_scenario": n_layers,
                "layer_index": i + 1,
                "rho_layer_ohmm": round(rhos[i], 4),
                "top_depth_m": round(cur_top, 4),
                "bottom_depth_m": round(bot_i, 4),
                "thickness_m": round(h_i, 4),
                "is_halfspace": is_hs,
                "lithology_label": liths[i],
            })
            cur_top = bot_i

    return pd.DataFrame(ves_rows), pd.DataFrame(lith_rows), sid


def inspect_field_datasets(dataset_dir, tubes_root):
    """Menjalankan EDA pada seluruh file pengukuran lapangan yang tersedia."""
    field_records = []
    candidates = [
        (os.path.join(dataset_dir, "DATA VES KERLAP 2026.xlsx"), "DATA VES KERLAP 2026.xlsx"),
        (os.path.join(dataset_dir, "Data_Kerja Praktik_VES_1.xlsx"), "Data_Kerja Praktik_VES_1.xlsx"),
        (os.path.join(dataset_dir, "Data_Kerja Praktik_VES_2.xlsx"), "Data_Kerja Praktik_VES_2.xlsx"),
        (os.path.join(tubes_root, "Data", "Data Set", "Data_Geolistrik_Formatted.xlsx"), "Data_Geolistrik_Formatted.xlsx"),
    ]
    for path, fname in candidates:
        if not os.path.exists(path):
            continue
        for sh in list_excel_sheets(path):
            try:
                df, v_unit = load_ves_excel(path, sheet_name=sh, config="Schlumberger", v_unit="auto")
                field_records.append({
                    "file": fname,
                    "sheet": str(sh),
                    "n_points": int(len(df)),
                    "ab2_min_m": float(df["AB2"].min()),
                    "ab2_max_m": float(df["AB2"].max()),
                    "rhoa_min_ohmm": round(float(df["RHOA_OBS"].min()), 2),
                    "rhoa_max_ohmm": round(float(df["RHOA_OBS"].max()), 2),
                    "rhoa_median_ohmm": round(float(df["RHOA_OBS"].median()), 2),
                    "v_unit_detected": v_unit,
                })
            except Exception as e:
                print(f"[WARN] Gagal membaca {fname} [{sh}]: {e}")
    return field_records


def generate_all(n_per_scenario=6000, seed=42):
    rng = np.random.default_rng(seed)
    dataset_dir = os.path.join(PROJECT_DIR, "dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    tubes_root = os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", ".."))

    all_lith = []
    cur_sid = 0
    scenario_stats = {}

    for nl in LAYER_SCENARIOS:
        df_v, df_l, cur_sid = generate_scenario(rng, nl, n_per_scenario, cur_sid)
        csv_v = os.path.join(dataset_dir, f"ves_synthetic_{nl}layer.csv")
        df_v.to_csv(csv_v, index=False)
        all_lith.append(df_l)

        ab2_cols = [f"AB2_{v:g}m" for v in AB2_REF]
        rho_cols = [f"rho{i}" for i in range(1, nl + 1)]
        h_cols = [f"h{i}" for i in range(1, nl)]
        scenario_stats[f"{nl}_layer"] = {
            "n_soundings": int(len(df_v)),
            "rhoa_min": round(float(df_v[ab2_cols].min().min()), 2),
            "rhoa_max": round(float(df_v[ab2_cols].max().max()), 2),
            "rhoa_median": round(float(np.median(df_v[ab2_cols].values)), 2),
            "target_cols": rho_cols + h_cols,
        }
        print(f"[OK] ves_synthetic_{nl}layer.csv : {len(df_v)} sounding | target={rho_cols + h_cols}")

    df_lith_all = pd.concat(all_lith, ignore_index=True)
    lith_csv = os.path.join(dataset_dir, "lithology_synthetic.csv")
    df_lith_all.to_csv(lith_csv, index=False)
    print(f"[OK] lithology_synthetic.csv : {len(df_lith_all)} baris lapisan (gabungan 2L+3L+4L)")
    print(df_lith_all["lithology_label"].value_counts())

    # EDA data lapangan + sintetis
    field_eda = inspect_field_datasets(dataset_dir, tubes_root)
    eda_summary = {
        "synthetic_scenarios": scenario_stats,
        "lithology_counts": {k: int(v) for k, v in df_lith_all["lithology_label"].value_counts().items()},
        "total_synthetic_soundings": int(sum(s["n_soundings"] for s in scenario_stats.values())),
        "total_synthetic_layers": int(len(df_lith_all)),
        "field_datasets": field_eda,
    }
    with open(os.path.join(dataset_dir, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # Salin dataset terpadu ke Data/Data Set/Data set terbaru VES Kelompok 03/
    ext_dir = os.path.join(tubes_root, "Data", "Data Set", "Data set terbaru VES Kelompok 03")
    os.makedirs(ext_dir, exist_ok=True)
    for fn in [
        "ves_synthetic_2layer.csv",
        "ves_synthetic_3layer.csv",
        "ves_synthetic_4layer.csv",
        "lithology_synthetic.csv",
        "eda_summary.json",
        "DATA VES KERLAP 2026.xlsx",
        "Data_Kerja Praktik_VES_1.xlsx",
        "Data_Kerja Praktik_VES_2.xlsx",
    ]:
        src_p = os.path.join(dataset_dir, fn)
        if os.path.exists(src_p):
            shutil.copy2(src_p, os.path.join(ext_dir, fn))
    formatted_src = os.path.join(tubes_root, "Data", "Data Set", "Data_Geolistrik_Formatted.xlsx")
    if os.path.exists(formatted_src):
        shutil.copy2(formatted_src, os.path.join(ext_dir, "Data_Geolistrik_Formatted.xlsx"))
    print(f"[OK] Seluruh dataset disalin ke: {ext_dir}")


if __name__ == "__main__":
    generate_all()
