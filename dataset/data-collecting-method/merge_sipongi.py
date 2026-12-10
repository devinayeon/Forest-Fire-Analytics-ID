from pathlib import Path
import pandas as pd

INPUT_DIR = Path(__file__).parent.parent / "sipongi-hotspots"
OUTPUT_FILE = INPUT_DIR / "sipongi_hotspots_2019_2025.csv"

# Ambil seluruh file XLSX tahunan
files = sorted(INPUT_DIR.glob("*.xlsx"))

if not files:
    raise FileNotFoundError("Tidak ditemukan file XLSX SiPongi.")

dataframes = []

for file in files:
    print(f"Membaca: {file.name}")

    df = pd.read_excel(file, dtype=object)

    # Dokumentasi asal data
    df["source_file"] = file.name

    dataframes.append(df)

# Gabungkan seluruh dataset
combined = pd.concat(dataframes, ignore_index=True)

# Simpan tanpa menghapus duplikasi secara otomatis
combined.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nPenggabungan selesai!")
print(f"Jumlah file    : {len(files)}")
print(f"Jumlah baris   : {len(combined):,}")
print(f"Jumlah kolom   : {len(combined.columns)}")
print(f"Output         : {OUTPUT_FILE}")
