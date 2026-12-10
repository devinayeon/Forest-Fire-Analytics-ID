# Forest Fire Analytics Indonesia

Analisis spasio-temporal dan prediksi aktivitas hotspot kebakaran hutan dan lahan (karhutla) di Indonesia berdasarkan faktor meteorologis. Proyek akhir mata kuliah Data Science, Kelompok 9, Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Jember, 2025/2026.

Analisis nasional dipakai untuk memilih wilayah. Analisis mendalam dan pemodelan difokuskan pada lima provinsi dengan deteksi hotspot MODIS terbanyak pada 2019-2025: Kalimantan Barat, Kalimantan Tengah, Sumatera Selatan, Nusa Tenggara Timur, dan Riau (52,4% deteksi MODIS nasional).

## Sumber data

| Data | Sumber | Isi | Lokasi |
|---|---|---|---|
| Titik panas (hotspot) | SiPongi+ Kementerian Kehutanan, <https://sipongi.gakkum.kehutanan.go.id/sebaran-titik-panas> | 743.985 deteksi 2019-2025: tanggal, waktu, koordinat, satelit, confidence, wilayah administratif | `dataset/sipongi-hotspots/` |
| Meteorologi harian | NASA POWER Daily API (komunitas AG), <https://power.larc.nasa.gov/> | T2M, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, WS10M, ALLSKY_SFC_SW_DWN untuk 871 grid, 2019-2025 | `dataset/nasa-power-meteorologis/` |
| Batas administratif | geoBoundaries (ADM1, ADM2), <https://www.geoboundaries.org/> | Batas provinsi dan kabupaten/kota | `dataset/data-administratif/` |

Data hotspot bersumber dari **SIPONGI KEMENHUT**, sesuai ketentuan pencantuman sumber SiPongi. Data meteorologi diperoleh dari NASA Langley Research Center (LaRC) POWER Project yang didanai NASA Earth Science/Applied Science Program.

## Struktur folder

```
Final Project/
├── dataset/
│   ├── sipongi-hotspots/            # XLSX unduhan SiPongi per periode + gabungan CSV
│   ├── nasa-power-meteorologis/     # cuaca harian per grid, hotspot + cuaca (event-level), metadata
│   ├── data-administratif/          # geoBoundaries ADM1 & ADM2 (GeoJSON)
│   ├── data-collecting-method/      # skrip pengumpulan data
│   ├── logs/                        # log pengambilan NASA POWER
│   └── processed/
│       ├── data-understanding/      # laporan kualitas data (notebook 01)
│       ├── cleaned/                 # tabel event dan cuaca hasil cleaning (notebook 01)
│       └── modeling/                # dataset grid-minggu dan dataset ML (notebook 02)
├── notebooks/
│   ├── 01_data_understanding_preparation.ipynb
│   ├── 02_build_ml_dataset.ipynb
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
├── src/common.py                    # path, konstanta, metrik, gaya grafik bersama
├── dashboard/                       # aplikasi Streamlit + data ringkas
├── models/                          # model XGBoost akhir (JSON)
├── reports/figures, reports/tables  # gambar dan tabel hasil analisis
└── laporan/                         # proposal, laporan, dan review (tidak ikut saat proyek dibagikan)
```


## Data berukuran besar

Paket ZIP berisi seluruh data. Repository Git tidak memuat berkas berikut karena ukurannya melebihi batas 100 MB per berkas di GitHub atau membuat repository terlalu besar:

| Berkas atau folder | Ukuran |
|---|---:|
| `dataset/sipongi-hotspots/` (XLSX per periode dan CSV gabungan) | 393 MB |
| `dataset/nasa-power-meteorologis/nasa_power_daily_by_sipongi_grid_20190101_20251231.csv` | 225 MB |
| `dataset/nasa-power-meteorologis/sipongi_hotspots_with_nasa_power.csv` | 163 MB |
| `dataset/processed/cleaned/` (2 CSV hasil cleaning) | 388 MB |
| `dataset/data-administratif/indonesia_adm2.geojson` | 152 MB |

Tanpa berkas tersebut, notebook 04 dan dashboard tetap bisa dijalankan karena hanya memakai `dataset/processed/modeling/`, `models/`, dan `dashboard/data/`. Notebook 01 sampai 03 membutuhkan berkas di atas: salin dari paket ZIP ke lokasi yang sama.

## Cara menjalankan

Python 3.12 direkomendasikan.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Jalankan notebook secara berurutan:

1. `01_data_understanding_preparation.ipynb`: pemeriksaan skema, missing value, validasi rentang, EDA awal, cleaning.
2. `02_build_ml_dataset.ipynb`: penanganan sensor dan celah arsip, pemilihan lima provinsi, agregasi grid-minggu, feature engineering, split temporal.
3. `03_eda.ipynb`: pola temporal, spasial, musiman, korelasi dan korelasi tertunda cuaca-hotspot.
4. `04_modeling.ipynb`: baseline, Random Forest, XGBoost Poisson, evaluasi temporal, permutation importance.

Dashboard:

```bash
streamlit run dashboard/app.py
```

Pengumpulan data ulang (opsional, butuh internet):

```bash
python dataset/data-collecting-method/merge_sipongi.py
python dataset/data-collecting-method/download_nasa_power_from_sipongi.py
```

## Keputusan analisis penting

1. **Sensor konsisten.** NOAA-20 (VIIRS) baru tercatat sejak 3 Februari 2022 dan menyumbang lebih dari 80% deteksi sejak itu. Perbandingan antartahun dan target model memakai MODIS saja.
2. **Celah arsip bukan nol.** 79 tanggal tidak memiliki satu pun catatan nasional, termasuk 8 Juli-16 September 2021. Tanggal tersebut diperlakukan sebagai data tidak diketahui.
3. **Split temporal.** Train: minggu target sampai 2023, validation: 2024, test: 2025. Hyperparameter dan model akhir dipilih pada validation; test hanya dipakai sekali untuk pelaporan.
4. **Hotspot bukan kebakaran terkonfirmasi.** Hotspot adalah piksel dengan anomali suhu; satu kejadian kebakaran dapat menghasilkan beberapa deteksi.
