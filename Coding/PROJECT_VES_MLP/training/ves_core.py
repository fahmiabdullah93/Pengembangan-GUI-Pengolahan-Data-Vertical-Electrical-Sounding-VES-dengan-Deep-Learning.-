"""
ves_core.py
-----------
Modul inti pemodelan ke depan (Forward Modelling) VES 1D menggunakan Filter Koefoed,
perhitungan faktor geometri, resistivitas semu, parser Excel cerdas untuk data lapangan,
interpolasi kurva log-log, inversi nonlinear Least Squares (TRF) untuk 2/3/4+ lapisan,
serta definisi arsitektur PyTorch MLP Regressor & MLP Classifier dengan Dropout.

Kelompok 3 — Teknik Geofisika ITERA
Diadaptasi dari `Least squeer VES.ipynb` dan disempurnakan sesuai Asistensi Tugas Besar 2.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Titik AB/2 referensi tetap (20 titik tersusun logaritmik: 1.5 m - 150.0 m)
AB2_REF = np.array([
    1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0,
    15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 65.0, 85.0, 110.0, 150.0
], dtype=float)

LAYER_SCENARIOS = (2, 3, 4)

MODEL_ARCHITECTURES = {
    "Model_1_MLP_Baseline": "Model 1: MLP Baseline (ReLU + Dropout)",
    "Model_2_Deep_MLP_BN": "Model 2: Deep MLP + BatchNorm + LeakyReLU",
    "Model_3_ResMLP_Skip": "Model 3: Residual MLP (Skip Connection + LayerNorm + GELU)",
}

LITHOLOGY_CLASSES = [
    "Lempung",
    "Lempung Pasiran",
    "Pasir",
    "Kerikil",
    "Batuan Lapuk",
    "Batuan Kompak",
]

LITHOLOGY_DESCRIPTIONS = {
    "Lempung": "Resistivitas sangat rendah (< 15 Ohm.m); material plastis berbutir halus, permeabilitas sangat rendah (akuitard).",
    "Lempung Pasiran": "Resistivitas rendah-menengah (15 - 40 Ohm.m); campuran lempung dan pasir halus, permeabilitas rendah.",
    "Pasir": "Resistivitas menengah (40 - 120 Ohm.m); lapisan berpori baik, berpotensi sebagai akuifer dangkal/menengah.",
    "Kerikil": "Resistivitas menengah-tinggi (120 - 320 Ohm.m); material aluvial kasar lepas, permeabilitas tinggi.",
    "Batuan Lapuk": "Resistivitas menengah-tinggi (180 - 500 Ohm.m); zona pelapukan/rekahan batuan dasar pada kedalaman menengah-dalam.",
    "Batuan Kompak": "Resistivitas tinggi (> 500 Ohm.m); batuan dasar (bedrock) masif/kompak dengan porositas sangat rendah.",
}


def VES1D(rho, thick, AB_2):
    """Forward modelling VES 1D menggunakan filter linier Koefoed 13 titik."""
    rho = np.asarray(rho, dtype=float)
    thick = np.asarray(thick, dtype=float)
    AB_2 = np.asarray(AB_2, dtype=float)

    nAB = len(AB_2)
    rho_app = np.zeros(nAB, dtype=float)

    q, f, m, x = 13, 10, 4.438, 0
    e = np.exp(np.log(10.0) / (2.0 * m))
    h = 2 * q - 2
    li = 1 + h
    l = len(rho)

    for ii in range(nAB):
        u_current = AB_2[ii] * np.exp(-f * np.log(10.0) / m - x)
        a = np.zeros(li, dtype=float)

        for i in range(li):
            w = l
            t = rho[l - 1]
            while w > 1:
                w -= 1
                aa = np.tanh(thick[w - 1] / u_current)
                t = (t + rho[w - 1] * aa) / (1.0 + t * aa / rho[w - 1])
            a[i] = t
            u_current *= e

        rho_a = (
            105 * a[0]
            - 262 * a[2]
            + 416 * a[4]
            - 746 * a[6]
            + 605 * a[8]
            - 4390 * a[10]
            + 13396 * a[12]
            - 27841 * a[14]
            + 16448 * a[16]
            + 8183 * a[18]
            + 2525 * a[20]
            + 336 * a[22]
            + 225 * a[24]
        ) / 10000.0
        rho_app[ii] = rho_a

    return rho_app


def geometry_factor(config, ab2, mn2):
    """Menghitung faktor geometri K untuk 5 konfigurasi elektroda."""
    ab2 = np.asarray(ab2, dtype=float)
    mn2 = np.asarray(mn2, dtype=float)

    if config == "Schlumberger":
        mn = 2.0 * mn2
        K = np.pi * ((ab2 ** 2) - (mn2 ** 2)) / mn
    elif config == "Wenner":
        a = mn2 * 2.0
        K = 2.0 * np.pi * a
    elif config == "Dipole-Dipole":
        a = mn2 * 2.0
        n = ab2 / a
        K = np.pi * a * n * (n + 1.0) * (n + 2.0)
    elif config == "Pole-Dipole":
        a = mn2 * 2.0
        n = ab2 / a
        K = 2.0 * np.pi * a * n * (n + 1.0)
    elif config == "Pole-Pole":
        a = mn2 * 2.0
        K = 2.0 * np.pi * a
    else:
        raise ValueError(f"Konfigurasi tidak dikenali: {config}")
    return K


def apparent_resistivity(config, ab2, mn2, current_ma, voltage_val, v_unit="mV", k_custom=None):
    """Menghitung resistivitas semu rho_a = K * (V / I)."""
    current_a = np.asarray(current_ma, dtype=float) / 1000.0
    if v_unit == "V":
        voltage_v = np.asarray(voltage_val, dtype=float)
    else:
        voltage_v = np.asarray(voltage_val, dtype=float) / 1000.0
    K = np.asarray(k_custom, dtype=float) if k_custom is not None else geometry_factor(config, ab2, mn2)
    rhoa = K * (voltage_v / np.maximum(current_a, 1e-12))
    return rhoa


def list_excel_sheets(source):
    """Mengembalikan daftar nama sheet pada file Excel."""
    xl = pd.ExcelFile(source)
    return list(xl.sheet_names)


def _extract_shifted_tail(raw_df):
    """
    Menangani kasus file lapangan seperti DATA VES KERLAP 2026.xlsx di mana
    beberapa baris bawah tergeser ke 4 kolom kanan (Unnamed: 12..15).
    """
    cols = list(raw_df.columns)
    norm = [str(c).upper().strip() for c in cols]
    if "AB/2" in norm and "MN/2" in norm:
        ab_idx = norm.index("AB/2")
        sub_main = raw_df.iloc[:, ab_idx:ab_idx + 4].copy()
        sub_main.columns = ["AB2", "MN2", "I", "V"]
        # Cek apakah ada blok 4 kolom numerik tambahan di sebelah kanan saat main bernilai NaN
        extra_start = ab_idx + 4
        if raw_df.shape[1] >= extra_start + 4:
            sub_extra = raw_df.iloc[:, extra_start:extra_start + 4].copy()
            sub_extra.columns = ["AB2", "MN2", "I", "V"]
            sub_extra = sub_extra.dropna()
            if not sub_extra.empty:
                sub_main = pd.concat([sub_main.dropna(), sub_extra], ignore_index=True)
        return sub_main
    return None


def load_ves_excel(source, sheet_name=0, config="Schlumberger", v_unit="auto", use_excel_k=True):
    """
    Membaca file Excel pengukuran VES lapangan dengan fleksibel:
    - Mendukung multi-sheet
    - Menangani kolom dengan spasi ('I '), huruf kecil ('i'), atau garis miring ('AB/2')
    - Menangani baris tergeser ke kanan (kasus DATA VES KERLAP 2026.xlsx)
    - Mendukung deteksi otomatis satuan tegangan (mV vs V) dan faktor K / Rho_App jika tersedia
    """
    raw_df = pd.read_excel(source, sheet_name=sheet_name)

    # Cek pola kolom standar dulu
    col_map = {}
    for c in raw_df.columns:
        cu = str(c).upper().strip().replace("_", " ").replace(".", "")
        if cu in ("AB/2", "AB2"):
            col_map[c] = "AB2"
        elif cu in ("MN/2", "MN2"):
            col_map[c] = "MN2"
        elif cu == "K":
            col_map[c] = "K"
        elif cu == "I" or cu.startswith("I (") or cu.startswith("I "):
            col_map[c] = "I"
        elif cu == "V" or cu.startswith("V (") or cu.startswith("V "):
            col_map[c] = "V"
        elif "RHO" in cu and ("APP" in cu or "OBS" in cu or "SEMU" in cu):
            col_map[c] = "RHOA_EXCEL"

    shifted = _extract_shifted_tail(raw_df)
    if shifted is not None and len(shifted.dropna()) > len(raw_df[list(col_map.keys())].dropna()):
        df = shifted.copy()
    else:
        keep_cols = [k for k in col_map.keys()]
        df = raw_df[keep_cols].rename(columns=col_map).copy()

    for req in ["AB2", "MN2", "I", "V"]:
        if req not in df.columns:
            raise ValueError(f"Kolom wajib '{req}' tidak ditemukan pada file/sheet Excel.")
        df[req] = pd.to_numeric(df[req], errors="coerce")

    if "K" in df.columns:
        df["K"] = pd.to_numeric(df["K"], errors="coerce")
    if "RHOA_EXCEL" in df.columns:
        df["RHOA_EXCEL"] = pd.to_numeric(df["RHOA_EXCEL"], errors="coerce")

    df = df.dropna(subset=["AB2", "MN2", "I", "V"]).reset_index(drop=True)
    df = df[(df["AB2"] > 0) & (df["MN2"] > 0) & (df["I"] > 0) & (df["V"] > 0)].reset_index(drop=True)

    if len(df) < 4:
        raise ValueError("Minimal diperlukan 4 titik pengukuran valid (AB2, MN2, I, V > 0).")

    k_vals = df["K"].values if (use_excel_k and "K" in df.columns and df["K"].notna().all()) else None

    # Deteksi otomatis satuan tegangan: mV vs Volt
    detected_unit = v_unit
    if v_unit == "auto":
        rho_if_mv = apparent_resistivity(config, df["AB2"], df["MN2"], df["I"], df["V"], v_unit="mV", k_custom=k_vals)
        rho_if_v = apparent_resistivity(config, df["AB2"], df["MN2"], df["I"], df["V"], v_unit="V", k_custom=k_vals)
        if "RHOA_EXCEL" in df.columns and df["RHOA_EXCEL"].notna().sum() >= 3:
            ref = df["RHOA_EXCEL"].dropna().values
            err_mv = np.mean(np.abs(rho_if_mv[:len(ref)] - ref))
            err_v = np.mean(np.abs(rho_if_v[:len(ref)] - ref))
            detected_unit = "V" if err_v < err_mv else "mV"
        else:
            # Jika semua V < 1.5 dan rho_if_mv median < 1.0 Ohm.m, kemungkinan besar data V dalam Volt
            if np.median(df["V"]) < 1.5 and np.median(rho_if_mv) < 1.0 <= np.median(rho_if_v):
                detected_unit = "V"
            else:
                detected_unit = "mV"

    df["RHOA_OBS"] = apparent_resistivity(
        config, df["AB2"], df["MN2"], df["I"], df["V"], v_unit=detected_unit, k_custom=k_vals
    )
    return df, detected_unit


def rms_error(obs, cal):
    """Menghitung Root Mean Square (RMS) Error (%) dalam skala logaritmik."""
    obs = np.maximum(np.asarray(obs, dtype=float), 1e-9)
    cal = np.maximum(np.asarray(cal, dtype=float), 1e-9)
    return float(np.sqrt(np.mean((np.log(obs) - np.log(cal)) ** 2)) * 100.0)


def interpolate_ves_curve(ab2_src, rhoa_src, ab2_ref=AB2_REF):
    """Interpolasi kurva sounding ke grid AB/2 referensi dalam ruang log-log."""
    ab2_src = np.asarray(ab2_src, dtype=float)
    rhoa_src = np.asarray(rhoa_src, dtype=float)

    mask = np.isfinite(ab2_src) & np.isfinite(rhoa_src) & (ab2_src > 0) & (rhoa_src > 0)
    ab2_src = ab2_src[mask]
    rhoa_src = rhoa_src[mask]

    if len(ab2_src) < 2:
        raise ValueError("Minimal diperlukan 2 titik AB/2 valid positif untuk interpolasi.")

    uniq_ab2 = np.unique(ab2_src)
    if len(uniq_ab2) < len(ab2_src):
        agg_rhoa = np.array([
            np.exp(np.mean(np.log(rhoa_src[ab2_src == u])))
            for u in uniq_ab2
        ])
        ab2_src = uniq_ab2
        rhoa_src = agg_rhoa
    else:
        order = np.argsort(ab2_src)
        ab2_src = ab2_src[order]
        rhoa_src = rhoa_src[order]

    log_x = np.log10(ab2_src)
    log_y = np.log10(rhoa_src)
    log_ref = np.log10(ab2_ref)

    log_interp = np.interp(log_ref, log_x, log_y, left=log_y[0], right=log_y[-1])
    return np.power(10.0, log_interp)


def compute_layer_depths(thick):
    """Menghitung kedalaman puncak (top) dan dasar (bottom) tiap lapisan."""
    thick = np.asarray(thick, dtype=float)
    nlayer = len(thick) + 1
    tops = [0.0]
    bottoms = []
    for h in thick:
        bottoms.append(tops[-1] + float(h))
        tops.append(bottoms[-1])
    bottoms.append(np.nan)
    return tops[:nlayer], bottoms[:nlayer]


class VESInversion:
    """Inversi nonlinear Least Squares (Trust Region Reflective) untuk N lapisan VES 1D."""

    def __init__(self, ab2, rho_obs, nlayer, max_iter=300):
        self.ab2 = np.asarray(ab2, dtype=float)
        self.obs = np.asarray(rho_obs, dtype=float)
        self.nlayer = int(nlayer)
        self.max_iter = int(max_iter)
        self.last_nfev = 0

    def unpack_model(self, x):
        rho = np.exp(x[:self.nlayer])
        thick = np.exp(x[self.nlayer:])
        return rho, thick

    def residual(self, x):
        rho, thick = self.unpack_model(x)
        calc = VES1D(rho, thick, self.ab2)
        calc = np.maximum(calc, 1e-9)
        misfit = np.log(self.obs) - np.log(calc)
        smooth = 0.05 * np.diff(x[:self.nlayer])
        return np.r_[misfit, smooth]

    def invert(self, rho0, thick0):
        x0 = np.log(np.r_[rho0, thick0])
        rho_min, rho_max = 1.0, 10000.0
        thick_min, thick_max = 0.5, 500.0

        lower_bounds = np.log([rho_min] * self.nlayer + [thick_min] * (self.nlayer - 1))
        upper_bounds = np.log([rho_max] * self.nlayer + [thick_max] * (self.nlayer - 1))
        x0 = np.clip(x0, lower_bounds + 1e-6, upper_bounds - 1e-6)

        sol = least_squares(
            self.residual,
            x0,
            method="trf",
            bounds=(lower_bounds, upper_bounds),
            max_nfev=self.max_iter,
        )
        self.last_nfev = int(sol.nfev)
        rho, thick = self.unpack_model(sol.x)
        calc = VES1D(rho, thick, self.ab2)
        rms = rms_error(self.obs, calc)
        return rho, thick, calc, rms


def build_torch_regressor(in_dim, out_dim, dropout_p=0.10, arch_name="Model_1_MLP_Baseline"):
    """Membangun salah satu dari 3 arsitektur PyTorch MLP Regressor."""
    import torch.nn as nn

    if arch_name == "Model_1_MLP_Baseline":
        class MLPBaselineReg(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, out_dim),
                )

            def forward(self, x):
                return self.net(x)

        return MLPBaselineReg()

    elif arch_name == "Model_2_Deep_MLP_BN":
        class DeepMLPBNReg(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 256),
                    nn.BatchNorm1d(256),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout_p),
                    nn.Linear(256, 128),
                    nn.BatchNorm1d(128),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout_p),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.LeakyReLU(0.1),
                    nn.Linear(64, 32),
                    nn.LeakyReLU(0.1),
                    nn.Linear(32, out_dim),
                )

            def forward(self, x):
                return self.net(x)

        return DeepMLPBNReg()

    elif arch_name == "Model_3_ResMLP_Skip":
        class ResBlock(nn.Module):
            def __init__(self, dim, dp):
                super().__init__()
                self.block = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim),
                    nn.GELU(),
                    nn.Dropout(dp),
                    nn.Linear(dim, dim),
                )

            def forward(self, x):
                return x + self.block(x)

        class ResMLPReg(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                )
                self.res1 = ResBlock(128, dropout_p)
                self.res2 = ResBlock(128, dropout_p)
                self.head = nn.Sequential(
                    nn.LayerNorm(128),
                    nn.Linear(128, 64),
                    nn.GELU(),
                    nn.Linear(64, out_dim),
                )

            def forward(self, x):
                x = self.stem(x)
                x = self.res1(x)
                x = self.res2(x)
                return self.head(x)

        return ResMLPReg()

    raise ValueError(f"Arsitektur Regressor tidak dikenal: {arch_name}")


def build_torch_classifier(in_dim, num_classes, dropout_p=0.20, arch_name="Model_1_MLP_Baseline"):
    """Membangun salah satu dari 3 arsitektur PyTorch MLP Classifier."""
    import torch.nn as nn

    if arch_name == "Model_1_MLP_Baseline":
        class MLPBaselineClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(32, 16),
                    nn.ReLU(),
                    nn.Linear(16, num_classes),
                )

            def forward(self, x):
                return self.net(x)

        return MLPBaselineClf()

    elif arch_name == "Model_2_Deep_MLP_BN":
        class DeepMLPBNClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.BatchNorm1d(128),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout_p),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout_p),
                    nn.Linear(64, 32),
                    nn.BatchNorm1d(32),
                    nn.LeakyReLU(0.1),
                    nn.Linear(32, 16),
                    nn.LeakyReLU(0.1),
                    nn.Linear(16, num_classes),
                )

            def forward(self, x):
                return self.net(x)

        return DeepMLPBNClf()

    elif arch_name == "Model_3_ResMLP_Skip":
        class ResBlockClf(nn.Module):
            def __init__(self, dim, dp):
                super().__init__()
                self.block = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim),
                    nn.GELU(),
                    nn.Dropout(dp),
                    nn.Linear(dim, dim),
                )

            def forward(self, x):
                return x + self.block(x)

        class ResMLPClf(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Linear(in_dim, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                )
                self.res1 = ResBlockClf(64, dropout_p)
                self.res2 = ResBlockClf(64, dropout_p)
                self.head = nn.Sequential(
                    nn.LayerNorm(64),
                    nn.Linear(64, 32),
                    nn.GELU(),
                    nn.Linear(32, num_classes),
                )

            def forward(self, x):
                x = self.stem(x)
                x = self.res1(x)
                x = self.res2(x)
                return self.head(x)

        return ResMLPClf()

    raise ValueError(f"Arsitektur Classifier tidak dikenal: {arch_name}")
