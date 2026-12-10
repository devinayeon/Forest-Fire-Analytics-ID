"""Attach NASA POWER daily weather to SiPongi hotspot records.

Approach
--------
1. Read a SiPongi point-level CSV/XLSX/TXT export.
2. Use each hotspot's latitude/longitude to identify its nearest NASA POWER
   meteorological grid cell (MERRA-2: 0.5 degree latitude x 0.625 degree longitude).
3. Request one daily time series per unique meteorological grid cell, caching
   each response so a restart does not repeat completed requests.
4. Save both a reusable weather-by-grid table and the original SiPongi rows
   enriched with NASA POWER values.

Important
---------
NASA POWER is gridded, not natively organized by Indonesian village/district.
The administrative columns in the enriched output are retained from SiPongi.
Multiple villages can receive identical weather values when they fall in the
same NASA grid cell. ALLSKY_SFC_SW_DWN has a coarser native grid (1 x 1 degree)
than the meteorological parameters, so some radiation values may repeat across
neighboring meteorological cells.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_DEFAULT = PROJECT_DIR / "sipongi-hotspots" / "sipongi_hotspots_2019_2025.csv"
OUTPUT_DIR = PROJECT_DIR / "nasa-power-meteorologis"
CACHE_DIR = OUTPUT_DIR / "cache_by_grid"
LOG_DIR = PROJECT_DIR / "logs"

START_DATE = "20190101"
END_DATE = "20251231"
COMMUNITY = "AG"
TIME_STANDARD = "UTC"
NASA_API = "https://power.larc.nasa.gov/api/temporal/daily/point"

# AG community daily variables.
PARAMETERS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "WS10M",
    "ALLSKY_SFC_SW_DWN",
]

# Native MERRA-2 meteorological grid cell centres used by NASA POWER.
# Latitude centres: -89.75 + n * 0.5
# Longitude centres: -179.6875 + n * 0.625
MET_LAT_ORIGIN = -89.75
MET_LAT_STEP = 0.5
MET_LON_ORIGIN = -179.6875
MET_LON_STEP = 0.625

ADMIN_COLUMNS = ["Provinsi", "Kab Kota", "Kecamatan", "Desa"]
SIPONGI_COLUMNS = [
    "Provinsi", "Kab Kota", "Kecamatan", "Desa", "Tanggal", "Waktu",
    "Satelit", "Confidence", "Latitude", "Longitude",
]
WEATHER_COLUMNS = PARAMETERS

# Flexible aliases for variations in downloaded SiPongi headers.
COLUMN_ALIASES = {
    "Provinsi": ["provinsi", "province"],
    "Kab Kota": ["kab kota", "kab/kota", "kabupaten/kota", "kabupaten", "kab_kota", "kab kota ", "kabupaten_kota"],
    "Kecamatan": ["kecamatan", "district", "subdistrict"],
    "Desa": ["desa", "kelurahan", "village"],
    "Tanggal": ["tanggal", "date", "detected date"],
    "Waktu": ["waktu", "time", "detected time"],
    "Satelit": ["satelit", "satellite"],
    "Confidence": ["confidence", "kepercayaan"],
    "Latitude": ["latitude", "lat"],
    "Longitude": ["longitude", "lon", "lng"],
}


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "ForestFireAnalyticsStudentProject/1.1"})
    return session


def read_sipongi_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File SiPongi tidak ditemukan: {path}\n"
            "Letakkan file XLSX/CSV/TXT pada lokasi tersebut atau gunakan --input."
        )

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype=object)
    elif suffix in {".csv", ".txt"}:
        # sep=None lets pandas infer comma, semicolon, or tab separators.
        # Try UTF-8 first, then common Indonesian Windows export encodings.
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=encoding, dtype=object)
                break
            except UnicodeDecodeError as exc:
                last_error = exc
        else:
            raise RuntimeError(f"Gagal membaca encoding file: {last_error}")
    else:
        raise ValueError("Format input harus XLSX, XLS, CSV, atau TXT.")

    df.columns = [str(c).strip() for c in df.columns]
    lower_to_original = {str(c).strip().casefold(): c for c in df.columns}
    rename: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            found = lower_to_original.get(alias.strip().casefold())
            if found is not None:
                rename[found] = canonical
                break
    df = df.rename(columns=rename)

    required = ["Tanggal", "Latitude", "Longitude"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing)
            + ". Kolom yang terbaca: " + ", ".join(map(str, df.columns))
        )

    # Ensure the four administrative fields exist so output schema is stable.
    for col in ADMIN_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Keep the familiar SiPongi column order, followed by any extra source fields.
    ordered = [c for c in SIPONGI_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in ordered]
    return df[ordered + extra].copy()


def parse_sipongi_dates(df: pd.DataFrame) -> pd.Series:
    """Return the corresponding UTC calendar date for NASA's daily UTC data.

    SiPongi screenshot examples use WIB. When a usable time exists, interpret
    it as Asia/Jakarta and convert to UTC before extracting the date. If time
    is absent/unparseable, fall back to the SiPongi date and log a warning.
    """
    local_dates = pd.to_datetime(df["Tanggal"], dayfirst=True, errors="coerce")
    if "Waktu" not in df.columns:
        logging.warning("Kolom Waktu tidak tersedia; Tanggal dianggap sebagai tanggal UTC.")
        return local_dates.dt.normalize()

    time_text = df["Waktu"].astype("string").str.extract(
        r"(\d{1,2}:\d{2}(?::\d{2})?)", expand=False
    )
    local_dt_text = local_dates.dt.strftime("%Y-%m-%d") + " " + time_text
    local_dt = pd.to_datetime(local_dt_text, errors="coerce")

    utc_date = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    valid_time = local_dt.notna()
    if valid_time.any():
        localized = local_dt.loc[valid_time].dt.tz_localize(
            "Asia/Jakarta", ambiguous="NaT", nonexistent="NaT"
        )
        utc_date.loc[valid_time] = (
            localized.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
        )

    fallback = ~valid_time & local_dates.notna()
    if fallback.any():
        logging.warning(
            "%d baris tidak memiliki waktu yang dapat dibaca; untuk baris ini "
            "Tanggal SiPongi digunakan tanpa konversi WIB ke UTC.", int(fallback.sum())
        )
        utc_date.loc[fallback] = local_dates.loc[fallback].dt.normalize()
    return utc_date


def snap_to_power_meteorology_grid(latitude: float, longitude: float) -> tuple[float, float]:
    """Snap a location to the nearest MERRA-2 meteorological grid centre."""
    lat_index = round((latitude - MET_LAT_ORIGIN) / MET_LAT_STEP)
    lon_index = round((longitude - MET_LON_ORIGIN) / MET_LON_STEP)
    grid_lat = MET_LAT_ORIGIN + lat_index * MET_LAT_STEP
    grid_lon = MET_LON_ORIGIN + lon_index * MET_LON_STEP
    return round(grid_lat, 4), round(grid_lon, 4)


def grid_id(latitude: float, longitude: float) -> str:
    return f"LAT_{latitude:+07.2f}_LON_{longitude:+08.4f}".replace("+", "p").replace("-", "m").replace(".", "d")


def parse_power_payload(payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    properties = payload.get("properties", {})
    parameter_data = properties.get("parameter") or properties.get("parameters")
    if not parameter_data:
        parameter_data = payload.get("parameter")
    if not isinstance(parameter_data, dict) or not parameter_data:
        raise RuntimeError(
            "Struktur JSON NASA POWER tidak dikenali. Top-level keys: "
            + ", ".join(map(str, payload.keys()))
        )

    df = pd.DataFrame(parameter_data)
    df.index = pd.to_datetime(df.index, format="%Y%m%d", errors="coerce")
    df.index.name = "NASA_Date_UTC"
    df = df.reset_index()
    df = df.replace([-999, -999.0, "-999"], pd.NA)

    metadata = payload.get("parameters", {})
    return df, metadata


def fetch_grid_weather(
    session: requests.Session,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    params = {
        "parameters": ",".join(PARAMETERS),
        "community": COMMUNITY,
        "longitude": f"{longitude:.4f}",
        "latitude": f"{latitude:.4f}",
        "start": start_date,
        "end": end_date,
        "format": "JSON",
        "time-standard": TIME_STANDARD,
    }
    response = session.get(NASA_API, params=params, timeout=180)
    response.raise_for_status()
    payload = response.json()
    df, parameter_metadata = parse_power_payload(payload)

    returned_coordinates = payload.get("geometry", {}).get("coordinates", [])
    if isinstance(returned_coordinates, list) and len(returned_coordinates) >= 2:
        returned_lon, returned_lat = returned_coordinates[0], returned_coordinates[1]
    else:
        returned_lat, returned_lon = latitude, longitude

    df.insert(0, "POWER_Grid_Latitude", latitude)
    df.insert(1, "POWER_Grid_Longitude", longitude)
    df.insert(2, "NASA_Returned_Latitude", returned_lat)
    df.insert(3, "NASA_Returned_Longitude", returned_lon)
    return df, parameter_metadata


def validate_date_range(start_date: str, end_date: str) -> None:
    for value, label in ((start_date, "START"), (end_date, "END")):
        if not re.fullmatch(r"\d{8}", value):
            raise ValueError(f"{label}_DATE harus berformat YYYYMMDD.")
    if pd.to_datetime(start_date) > pd.to_datetime(end_date):
        raise ValueError("START_DATE tidak boleh setelah END_DATE.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ambil data NASA POWER pada grid yang mencakup hotspot SiPongi."
    )
    parser.add_argument("--input", type=Path, default=INPUT_DEFAULT,
                        help="File SiPongi XLSX/CSV/TXT level titik.")
    parser.add_argument("--start", default=START_DATE, help="Tanggal awal YYYYMMDD.")
    parser.add_argument("--end", default=END_DATE, help="Tanggal akhir YYYYMMDD.")
    parser.add_argument("--limit-cells", type=int, default=None,
                        help="Batasi jumlah grid untuk uji coba, misalnya 3.")
    parser.add_argument("--sleep", type=float, default=1.2,
                        help="Jeda antar-request NASA POWER dalam detik.")
    args = parser.parse_args()
    validate_date_range(args.start, args.end)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / "nasa_power_from_sipongi.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    sipongi = read_sipongi_file(args.input)
    sipongi["Latitude"] = pd.to_numeric(sipongi["Latitude"], errors="coerce")
    sipongi["Longitude"] = pd.to_numeric(sipongi["Longitude"], errors="coerce")
    sipongi["_NASA_DATE"] = parse_sipongi_dates(sipongi)
    sipongi["_source_row_order"] = range(len(sipongi))

    valid_coords = (
        sipongi["Latitude"].between(-90, 90)
        & sipongi["Longitude"].between(-180, 180)
    )
    valid = sipongi[valid_coords & sipongi["_NASA_DATE"].notna()].copy()
    if valid.empty:
        raise RuntimeError("Tidak ada baris SiPongi dengan tanggal dan koordinat valid.")

    # Keep a row-level mapping. Each hotspot is assigned using its own coordinate,
    # while requests are deduplicated by the native meteorology cell.
    snapped = valid.apply(
        lambda r: snap_to_power_meteorology_grid(float(r["Latitude"]), float(r["Longitude"])),
        axis=1,
        result_type="expand",
    )
    valid["POWER_Grid_Latitude"] = snapped[0].astype(float)
    valid["POWER_Grid_Longitude"] = snapped[1].astype(float)
    valid["POWER_Grid_ID"] = [
        grid_id(lat, lon)
        for lat, lon in zip(valid["POWER_Grid_Latitude"], valid["POWER_Grid_Longitude"])
    ]

    cells = (
        valid[["POWER_Grid_ID", "POWER_Grid_Latitude", "POWER_Grid_Longitude"]]
        .drop_duplicates("POWER_Grid_ID")
        .sort_values("POWER_Grid_ID")
        .reset_index(drop=True)
    )
    if args.limit_cells is not None:
        cells = cells.head(max(args.limit_cells, 0)).copy()
        allowed_ids = set(cells["POWER_Grid_ID"])
        valid = valid[valid["POWER_Grid_ID"].isin(allowed_ids)].copy()

    logging.info("File SiPongi: %s", args.input)
    logging.info("Baris hotspot valid: %d", len(valid))
    logging.info("Grid POWER unik yang akan diminta: %d", len(cells))
    logging.info("Parameter: %s", ", ".join(PARAMETERS))

    session = make_session()
    frames: list[pd.DataFrame] = []
    failed: list[dict[str, str]] = []
    metadata_by_grid: dict[str, Any] = {}

    for i, row in enumerate(cells.itertuples(index=False), start=1):
        cell_id = row.POWER_Grid_ID
        lat = float(row.POWER_Grid_Latitude)
        lon = float(row.POWER_Grid_Longitude)
        cache_path = CACHE_DIR / f"{cell_id}.csv"
        metadata_path = CACHE_DIR / f"{cell_id}.json"

        if cache_path.exists() and cache_path.stat().st_size > 100:
            logging.info("[%d/%d] Cache: %s", i, len(cells), cell_id)
            weather = pd.read_csv(cache_path, parse_dates=["NASA_Date_UTC"])
            if metadata_path.exists():
                metadata_by_grid[cell_id] = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            logging.info("[%d/%d] Request NASA POWER: %s (%.4f, %.4f)",
                         i, len(cells), cell_id, lat, lon)
            try:
                weather, parameter_metadata = fetch_grid_weather(
                    session, lat, lon, args.start, args.end
                )
                weather.insert(0, "POWER_Grid_ID", cell_id)
                weather.to_csv(cache_path, index=False)
                metadata_path.write_text(
                    json.dumps(parameter_metadata, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
                metadata_by_grid[cell_id] = parameter_metadata
            except Exception as exc:  # noqa: BLE001
                logging.exception("Gagal mengambil grid %s", cell_id)
                failed.append({"POWER_Grid_ID": cell_id, "error": str(exc)})
                continue
            time.sleep(max(args.sleep, 0.0))

        if "POWER_Grid_ID" not in weather.columns:
            weather.insert(0, "POWER_Grid_ID", cell_id)
        frames.append(weather)

    if not frames:
        raise RuntimeError("Tidak ada data NASA POWER yang berhasil dikumpulkan.")

    weather_all = pd.concat(frames, ignore_index=True)
    weather_all["NASA_Date_UTC"] = pd.to_datetime(weather_all["NASA_Date_UTC"], errors="coerce")
    weather_all = weather_all.sort_values(["POWER_Grid_ID", "NASA_Date_UTC"])
    grid_output = OUTPUT_DIR / f"nasa_power_daily_by_sipongi_grid_{args.start}_{args.end}.csv"
    weather_all.to_csv(grid_output, index=False, date_format="%Y-%m-%d")

    # Administrative lookup that retains SiPongi's exact administrative labels.
    area_cols = [c for c in ADMIN_COLUMNS if c in valid.columns]
    admin_mapping = (
        valid[area_cols + ["POWER_Grid_ID", "POWER_Grid_Latitude", "POWER_Grid_Longitude"]]
        .drop_duplicates()
        .sort_values(area_cols + ["POWER_Grid_ID"])
    )
    admin_output = OUTPUT_DIR / "sipongi_admin_to_power_grid.csv"
    admin_mapping.to_csv(admin_output, index=False)

    # Enrich every original SiPongi row. Rows without a usable date/coordinate
    # are retained with empty POWER fields instead of silently being discarded.
    merge_weather = weather_all[[
        "POWER_Grid_ID", "NASA_Date_UTC", *WEATHER_COLUMNS
    ]].copy()
    enriched = sipongi.copy()
    enriched["NASA_Date_UTC"] = enriched["_NASA_DATE"]
    enriched["POWER_Grid_ID"] = pd.NA
    enriched["POWER_Grid_Latitude"] = pd.NA
    enriched["POWER_Grid_Longitude"] = pd.NA
    enriched.loc[valid.index, "POWER_Grid_ID"] = valid["POWER_Grid_ID"]
    enriched.loc[valid.index, "POWER_Grid_Latitude"] = valid["POWER_Grid_Latitude"]
    enriched.loc[valid.index, "POWER_Grid_Longitude"] = valid["POWER_Grid_Longitude"]
    enriched = enriched.merge(
        merge_weather,
        on=["POWER_Grid_ID", "NASA_Date_UTC"],
        how="left",
        validate="many_to_one",
        sort=False,
    ).sort_values("_source_row_order")
    enriched = enriched.drop(columns=["_NASA_DATE", "_source_row_order"], errors="ignore")
    enriched_output = OUTPUT_DIR / "sipongi_hotspots_with_nasa_power.csv"
    enriched.to_csv(enriched_output, index=False, date_format="%Y-%m-%d")

    metadata_output = OUTPUT_DIR / "nasa_power_parameter_metadata_by_grid.json"
    metadata_output.write_text(
        json.dumps(metadata_by_grid, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    if failed:
        pd.DataFrame(failed).to_csv(OUTPUT_DIR / "nasa_power_failed_grids.csv", index=False)
        logging.warning("Ada %d grid gagal. Lihat nasa_power_failed_grids.csv", len(failed))

    matched = int(enriched[WEATHER_COLUMNS].notna().any(axis=1).sum())
    logging.info("Selesai. Grid CSV: %s", grid_output)
    logging.info("Mapping admin: %s", admin_output)
    logging.info("Hotspot + cuaca: %s", enriched_output)
    logging.info("Baris hotspot dengan setidaknya satu nilai cuaca: %d/%d", matched, len(enriched))
    logging.info("NASA POWER community=%s; time-standard=%s", COMMUNITY, TIME_STANDARD)
    logging.info("ALLSKY_SFC_SW_DWN disimpan bersama parameter lain dalam satuan komunitas AG.")


if __name__ == "__main__":
    main()
