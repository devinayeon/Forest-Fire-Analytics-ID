"""Konfigurasi dan fungsi bersama untuk seluruh notebook Forest Fire Analytics Indonesia.

Semua path dihitung dari root project sehingga notebook dapat dijalankan dari folder
`notebooks/` maupun dari root project.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, mean_squared_error, r2_score


def find_project_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "dataset").is_dir() and (candidate / "src").is_dir():
            return candidate
    raise FileNotFoundError("Root project (berisi folder dataset/ dan src/) tidak ditemukan.")


ROOT = find_project_root(Path(__file__).resolve().parent)
DATA = ROOT / "dataset"
NASA_DIR = DATA / "nasa-power-meteorologis"
ADMIN_DIR = DATA / "data-administratif"
PROCESSED = DATA / "processed"
UNDERSTANDING_DIR = PROCESSED / "data-understanding"
CLEANED_DIR = PROCESSED / "cleaned"
MODELING_DIR = PROCESSED / "modeling"

CLEAN_EVENTS = CLEANED_DIR / "sipongi_hotspots_with_nasa_power_clean.csv"
CLEAN_NASA = CLEANED_DIR / "nasa_power_daily_by_grid_clean.csv"
ADM1_FILE = ADMIN_DIR / "indonesia_adm1.geojson"

GRID_WEEK_FILE = MODELING_DIR / "grid_week_top5_modis.csv"
ML_FILE = MODELING_DIR / "ml_dataset_top5_modis.csv"
GRID_PROVINCE_FILE = MODELING_DIR / "grid_province.csv"

FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
MODEL_DIR = ROOT / "models"
DASHBOARD_DATA = ROOT / "dashboard" / "data"
for _folder in (MODELING_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, DASHBOARD_DATA):
    _folder.mkdir(parents=True, exist_ok=True)

# Sensor yang tersedia konsisten 2019-2025. NOAA-20 (VIIRS) baru muncul Februari 2022.
SENSOR = "NASA-MODIS"

# Lima provinsi dengan deteksi MODIS terbanyak 2019-2025 (diverifikasi ulang di notebook 02).
TOP5 = ["Kalimantan Barat", "Kalimantan Tengah", "Sumatera Selatan", "Nusa Tenggara Timur", "Riau"]

# Harmonisasi nama SiPongi ke 34 provinsi sesuai batas ADM1 geoBoundaries.
PROVINCE_HARMONIZATION = {
    "Papua Selatan": "Papua",
    "Papua Tengah": "Papua",
    "Papua Pegunungan": "Papua",
    "Papua Barat Daya": "Papua Barat",
    "IKN": "Kalimantan Timur",
    "Bangka Belitung": "Kepulauan Bangka Belitung",
    "Yogyakarta": "Daerah Istimewa Yogyakarta",
}
ADM1_TO_SIPONGI = {
    "Aceh": "Aceh", "Bali": "Bali", "Bangka-Belitung Islands": "Kepulauan Bangka Belitung",
    "Banten": "Banten", "Bengkulu": "Bengkulu", "Central Java": "Jawa Tengah",
    "Central Kalimantan": "Kalimantan Tengah", "Central Sulawesi": "Sulawesi Tengah",
    "East Java": "Jawa Timur", "East Kalimantan": "Kalimantan Timur",
    "East Nusa Tenggara": "Nusa Tenggara Timur", "Gorontalo": "Gorontalo",
    "Jakarta Special Capital Region": "DKI Jakarta", "Jambi": "Jambi", "Lampung": "Lampung",
    "Maluku": "Maluku", "North Kalimantan": "Kalimantan Utara", "North Maluku": "Maluku Utara",
    "North Sulawesi": "Sulawesi Utara", "North Sumatra": "Sumatera Utara", "Papua": "Papua",
    "Riau": "Riau", "Riau Islands": "Kepulauan Riau", "South Kalimantan": "Kalimantan Selatan",
    "South Sulawesi": "Sulawesi Selatan", "South Sumatra": "Sumatera Selatan",
    "Southeast Sulawesi": "Sulawesi Tenggara", "Special Region of Yogyakarta": "Daerah Istimewa Yogyakarta",
    "West Java": "Jawa Barat", "West Kalimantan": "Kalimantan Barat",
    "West Nusa Tenggara": "Nusa Tenggara Barat", "West Papua": "Papua Barat",
    "West Sulawesi": "Sulawesi Barat", "West Sumatra": "Sumatera Barat",
}

METEO_DAILY = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR", "WS10M", "ALLSKY_SFC_SW_DWN"]
WEATHER_WEEK = [
    "temperature_mean_week", "temperature_max_week", "temperature_min_week", "humidity_mean_week",
    "rainfall_sum_week", "dry_days_week", "wind_speed_mean_week", "solar_radiation_mean_week",
]
WEATHER_4W = ["rainfall_sum_4w", "temperature_mean_4w", "humidity_mean_4w"]
HISTORY = ["hotspot_count_week", "hotspot_lag_1w", "hotspot_lag_2w", "hotspot_lag_4w"]
CONTEXT = ["target_week_sin", "target_week_cos", "grid_latitude", "grid_longitude"]
FEATURES = WEATHER_WEEK + WEATHER_4W + HISTORY + CONTEXT
TARGET = "target_hotspot_next_week"

FEATURE_GROUP = {
    **{c: "Meteorologi" for c in WEATHER_WEEK + WEATHER_4W},
    **{c: "Riwayat hotspot" for c in HISTORY},
    **{c: "Musim & lokasi" for c in CONTEXT},
}

TRAIN_END = pd.Timestamp("2023-12-31")
VALIDATION_END = pd.Timestamp("2024-12-31")
TEST_END = pd.Timestamp("2025-12-31")

# Warna kategorikal tetap per provinsi (urutan slot palet tervalidasi CVD; warna mengikuti entitas, bukan peringkat).
PROVINCE_COLORS = {
    "Kalimantan Barat": "#257de0",
    "Kalimantan Tengah": "#f47230",
    "Sumatera Selatan": "#00b894",
    "Nusa Tenggara Timur": "#f2a600",
    "Riau": "#ee7fac",
}
SENSOR_COLORS = {"NASA-MODIS": "#257de0", "NASA-NOAA20": "#f47230"}
MUTED = "#9c9c9c"
TEXT_SECONDARY = "#666666"
# Ramp sekuensial satu hue, terang ke gelap. Hotspot memakai oranye, curah hujan memakai biru.
BLUE_RAMP = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#fff4ed", "#fdd8c2", "#fab995", "#f69766", "#f47230", "#d85a1c", "#b04612", "#86340c"]
# Divergen: biru <-> merah dengan titik tengah abu-abu netral.
DIVERGING_RAMP = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9b9b9", "#ec4647", "#a51f20"]


def make_cmap(ramp: list[str], name: str):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, ramp)


def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "font.size": 10,
    })


def save_figure(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def harmonize_province(series: pd.Series) -> pd.Series:
    return series.replace(PROVINCE_HARMONIZATION)


def load_events(columns: list[str]) -> pd.DataFrame:
    """Baca tabel event SiPongi hasil cleaning. Kolom tanggal dibaca sebagai teks lalu diparse eksplisit."""
    events = pd.read_csv(CLEAN_EVENTS, usecols=columns, dtype="string", engine="pyarrow")
    for col in ("Tanggal", "NASA_Date_UTC"):
        if col in events.columns:
            events[col] = pd.to_datetime(events[col], format="%Y-%m-%d")
    if "Provinsi" in events.columns:
        events["Provinsi"] = harmonize_province(events["Provinsi"])
    return events


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-6, None)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "Poisson_deviance": mean_poisson_deviance(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }
