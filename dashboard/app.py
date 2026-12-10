"""Dashboard Forest Fire Analytics Indonesia.

Jalankan dari root project:
    streamlit run dashboard/app.py

Dashboard hanya membaca file ringkas di dashboard/data/ yang dihasilkan notebook 03 dan 04.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

DATA = Path(__file__).resolve().parent / "data"
TOP5 = ["Kalimantan Barat", "Kalimantan Tengah", "Sumatera Selatan", "Nusa Tenggara Timur", "Riau"]
COLORS = {"Kalimantan Barat": "#257de0", "Kalimantan Tengah": "#f47230", "Sumatera Selatan": "#00b894",
          "Nusa Tenggara Timur": "#f2a600", "Riau": "#ee7fac"}
SENSOR_COLORS = {"NASA-MODIS": "#257de0", "NASA-NOAA20": "#f47230"}
ORANGE_SCALE = ["#fff4ed", "#fab995", "#f47230", "#b04612", "#86340c"]
DIVERGING = [[0, "#1757ac"], [0.5, "#efefef"], [1, "#a51f20"]]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
TARGET = "target_hotspot_next_week"
BEST = "XGBoost Poisson"

st.set_page_config(page_title="Forest Fire Analytics Indonesia", layout="wide")


@st.cache_data
def load():
    return {
        "year_sensor": pd.read_csv(DATA / "national_year_sensor.csv"),
        "ranking": pd.read_csv(DATA / "province_ranking.csv"),
        "grid": pd.read_csv(DATA / "grid_map.csv"),
        "week": pd.read_csv(DATA / "province_week.csv", parse_dates=["week_start"]),
        "corr": pd.read_csv(DATA / "correlation.csv"),
        "lag": pd.read_csv(DATA / "lagged_correlation.csv"),
        "gaps": pd.read_csv(DATA / "observation_gaps.csv", parse_dates=["mulai", "selesai"]),
        "pred": pd.read_csv(DATA / "test_predictions.csv", parse_dates=["target_week_start"]),
        "metrics": pd.read_csv(DATA / "model_metrics_test.csv"),
        "importance": pd.read_csv(DATA / "feature_importance.csv"),
        "forecast": pd.read_csv(DATA / "forecast_latest_week.csv", parse_dates=["week_start", "target_week_start"]),
    }


def fmt(n: float, decimals: int = 0) -> str:
    """Format angka gaya Indonesia: titik ribuan, koma desimal."""
    return f"{n:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def base_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=96, b=8), plot_bgcolor="white",
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left"), separators=",.",
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title_text=""),
                      hovermode="closest")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ececec")
    return fig


d = load()

st.title("Aktivitas Hotspot Karhutla di Lima Provinsi Utama Indonesia",
         help="Sumber: hotspot MODIS dari SIPONGI KEMENHUT dan cuaca harian NASA POWER, 2019-2025.")

f1, f2 = st.columns([3, 2])
provinces = f1.multiselect("Provinsi", TOP5, default=TOP5)
years = f2.slider("Rentang tahun", 2019, 2025, (2019, 2025))
if not provinces:
    st.warning("Pilih minimal satu provinsi untuk menampilkan data.")
    st.stop()

week = d["week"][d["week"]["province"].isin(provinces) & d["week"]["week_start"].dt.year.between(*years)]

tab_sum, tab_space, tab_time, tab_meteo, tab_pred = st.tabs(
    ["Ringkasan", "Sebaran spasial", "Pola waktu", "Cuaca dan hotspot", "Prediksi minggu depan"])

# ---------------------------------------------------------------- Ringkasan
with tab_sum:
    total = week["hotspot"].sum()
    yearly = week.groupby(week["week_start"].dt.year)["hotspot"].sum()
    peak_month = week.groupby(week["week_start"].dt.month)["hotspot"].sum().idxmax()
    share_dry = week[week["week_start"].dt.month.isin([7, 8, 9, 10])]["hotspot"].sum() / total * 100 if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deteksi MODIS", fmt(total))
    c2.metric("Tahun tertinggi", f"{yearly.idxmax()}",
              help=f"{fmt(yearly.max())} deteksi MODIS pada {yearly.idxmax()}")
    c3.metric("Bulan puncak", MONTHS[peak_month - 1])
    c4.metric("Porsi Juli-Oktober", f"{share_dry:.0f}%")

    left, right = st.columns(2)
    ys = d["year_sensor"].melt(id_vars="tahun", var_name="sensor", value_name="deteksi")
    fig = px.bar(ys, x="tahun", y="deteksi", color="sensor", color_discrete_map=SENSOR_COLORS,
                 title="Deteksi nasional per tahun menurut sensor (NOAA-20 mulai Feb 2022)",
                 labels={"tahun": "Tahun", "deteksi": "Jumlah deteksi", "sensor": "Sensor"})
    left.plotly_chart(base_layout(fig), use_container_width=True)

    rank = d["ranking"].sort_values("deteksi_modis", ascending=False).head(12).iloc[::-1]
    rank["warna"] = rank["provinsi"].map(COLORS).fillna("#9c9c9c")
    fig = go.Figure(go.Bar(x=rank["deteksi_modis"], y=rank["provinsi"], orientation="h", marker_color=rank["warna"],
                           hovertemplate="%{y}: %{x:,} deteksi MODIS<extra></extra>"))
    fig.update_layout(title="12 provinsi dengan deteksi MODIS terbanyak, 2019-2025 (berwarna: lima provinsi fokus)")
    right.plotly_chart(base_layout(fig), use_container_width=True)

# ---------------------------------------------------------------- Spasial
with tab_space:
    grid = d["grid"][d["grid"]["detections_modis"] > 0]
    scope = st.radio("Cakupan peta", ["Lima provinsi terpilih", "Seluruh Indonesia"], horizontal=True)
    if scope == "Lima provinsi terpilih":
        grid = grid[grid["province"].isin(provinces)]
    fig = px.scatter_map(grid, lat="grid_latitude", lon="grid_longitude", size="detections_modis",
                         color="detections_modis", color_continuous_scale=ORANGE_SCALE, size_max=22, zoom=3.6,
                         center={"lat": -2.5, "lon": 117}, map_style="carto-positron", hover_name="province",
                         hover_data={"detections_modis": True, "grid_latitude": ":.2f", "grid_longitude": ":.2f"},
                         labels={"detections_modis": "Deteksi MODIS", "grid_latitude": "Lintang", "grid_longitude": "Bujur"},
                         title="Deteksi MODIS per grid NASA POWER (0,5° × 0,625°), 2019-2025")
    st.plotly_chart(base_layout(fig, 520), use_container_width=True)

    dens = d["ranking"].sort_values("deteksi_per_1000km2", ascending=False).head(12)
    st.subheader("Kepadatan deteksi per luas wilayah",
                 help="Jumlah deteksi MODIS 2019-2025 dibagi luas provinsi (km²) dari geoBoundaries.")
    st.dataframe(dens[["provinsi", "deteksi_modis", "luas_km2", "deteksi_per_1000km2"]].rename(columns={
        "provinsi": "Provinsi", "deteksi_modis": "Deteksi MODIS", "luas_km2": "Luas (km²)",
        "deteksi_per_1000km2": "Deteksi per 1.000 km²"}).style.format({
            "Deteksi MODIS": fmt, "Luas (km²)": fmt, "Deteksi per 1.000 km²": lambda v: fmt(v, 1)}),
        hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- Pola waktu
with tab_time:
    fig = px.line(week, x="week_start", y="hotspot", color="province", color_discrete_map=COLORS,
                  category_orders={"province": TOP5},
                  labels={"week_start": "Minggu", "hotspot": "Deteksi per minggu", "province": "Provinsi"},
                  title="Deteksi MODIS mingguan per provinsi")
    for _, g in d["gaps"][d["gaps"]["jumlah_hari"] >= 7].iterrows():
        fig.add_vrect(x0=g["mulai"], x1=g["selesai"], fillcolor="#d9d9d9", opacity=0.5, line_width=0,
                      annotation_text="celah arsip", annotation_position="top left")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(base_layout(fig, 420), use_container_width=True)

    heat = week.assign(tahun=week["week_start"].dt.year, bulan=week["week_start"].dt.month)
    heat = heat.pivot_table(index="tahun", columns="bulan", values="hotspot", aggfunc=lambda v: v.sum(min_count=1), dropna=False)
    heat = heat.reindex(columns=range(1, 13))  # bulan tanpa data (celah arsip) tetap kosong, bukan nol
    fig = px.imshow(heat, x=MONTHS, y=[str(y) for y in heat.index], color_continuous_scale=ORANGE_SCALE, text_auto=",.0f",
                    aspect="auto", labels={"x": "Bulan", "y": "Tahun", "color": "Deteksi"},
                    title="Deteksi MODIS per bulan untuk provinsi terpilih (Jul-Sep 2021: celah arsip)")
    fig.update_yaxes(type="category")
    st.plotly_chart(base_layout(fig, 360), use_container_width=True)

# ---------------------------------------------------------------- Cuaca
with tab_meteo:
    prov = st.columns([2, 3])[0].selectbox("Provinsi untuk grafik deret waktu", provinces)
    p = week[week["province"] == prov]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=(f"Deteksi MODIS per minggu, {prov}", "Curah hujan per minggu (mm), rata-rata grid"))
    fig.add_trace(go.Scatter(x=p["week_start"], y=p["hotspot"], line=dict(color=COLORS[prov], width=2),
                             name="Deteksi", hovertemplate="%{x|%d %b %Y}: %{y:,} deteksi<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=p["week_start"], y=p["rainfall_mm"], line=dict(color="#1757ac", width=1.6),
                             name="Curah hujan", hovertemplate="%{x|%d %b %Y}: %{y:.1f} mm<extra></extra>"), row=2, col=1)
    fig.update_layout(showlegend=False, hovermode="x unified")
    st.plotly_chart(base_layout(fig, 480).update_layout(margin=dict(t=32)), use_container_width=True)

    left, right = st.columns(2)
    corr_vars = ["Curah hujan (minggu)", "Curah hujan (4 minggu)", "Hari kering", "Kelembapan relatif",
                 "Temperatur maksimum", "Temperatur rata-rata", "Kecepatan angin", "Radiasi matahari"]
    rho = (d["corr"].pivot(index="provinsi", columns="variabel", values="spearman_rho")
           .reindex(index=TOP5 + ["Lima provinsi"], columns=corr_vars))
    fig = px.imshow(rho.round(2), color_continuous_scale=DIVERGING, zmin=-0.7, zmax=0.7, text_auto=True, aspect="auto",
                    labels={"color": "ρ Spearman", "x": "", "y": ""}, title="Korelasi Spearman hotspot mingguan dengan cuaca (biru: negatif)")
    left.plotly_chart(base_layout(fig, 420), use_container_width=True)
    lag = d["lag"][d["lag"]["provinsi"].isin(provinces) & (d["lag"]["variabel"] == "Curah hujan")]
    fig = px.line(lag, x="minggu_sebelumnya", y="spearman_rho", color="provinsi", markers=True, color_discrete_map=COLORS,
                  labels={"minggu_sebelumnya": "Jumlah minggu hujan sebelum minggu hotspot", "spearman_rho": "ρ Spearman",
                          "provinsi": "Provinsi"}, title="Korelasi tertunda: total hujan k minggu sebelumnya")
    fig.update_xaxes(tickvals=[1, 2, 4, 8, 12])
    right.plotly_chart(base_layout(fig, 420), use_container_width=True)

# ---------------------------------------------------------------- Prediksi
with tab_pred:
    st.subheader("Kinerja pada data 2025", help="Model dilatih dengan data 2019-2024, lalu diuji pada 2025. "
                 "Angka adalah rata-rata per grid per minggu.")
    m = d["metrics"].set_index("model")
    best, pers = m.loc[BEST], m.loc["Persistensi"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Galat absolut rata-rata (MAE)", fmt(best['MAE'], 2),
              f"{(best['MAE'] - pers['MAE']) / pers['MAE'] * 100:+.0f}% vs persistensi", delta_color="inverse")
    c2.metric("Poisson deviance", fmt(best['Poisson_deviance'], 2),
              f"{(best['Poisson_deviance'] - pers['Poisson_deviance']) / pers['Poisson_deviance'] * 100:+.0f}% vs persistensi",
              delta_color="inverse")
    c3.metric("R²", fmt(best['R2'], 2))

    pred = d["pred"][d["pred"]["province"].isin(provinces)]
    wk = pred.groupby("target_week_start")[[TARGET, BEST]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wk["target_week_start"], y=wk[TARGET], name="Aktual", line=dict(color="#191919", width=2)))
    fig.add_trace(go.Scatter(x=wk["target_week_start"], y=wk[BEST], name="Prediksi XGBoost", line=dict(color="#f47230", width=2)))
    fig.update_layout(title="Total deteksi mingguan 2025 untuk provinsi terpilih: aktual vs prediksi", hovermode="x unified",
                      yaxis_title="Deteksi per minggu")
    st.plotly_chart(base_layout(fig, 380), use_container_width=True)

    show = d["metrics"].rename(columns={"model": "Model", "MAE": "Galat absolut rata-rata (MAE)",
                                        "RMSE": "Akar galat kuadrat rata-rata (RMSE)",
                                        "Poisson_deviance": "Poisson deviance"}).round(3)
    st.subheader("Perbandingan model (test 2025)")
    num_cols = show.columns.drop("Model")
    st.dataframe(show.style.format({c: lambda v: fmt(v, 3) for c in num_cols}),
                   hide_index=True, use_container_width=True)
    imp = d["importance"].head(10).iloc[::-1]
    group_colors = {"Riwayat hotspot": "#f47230", "Meteorologi": "#257de0", "Musim & lokasi": "#00b894"}
    fig = px.bar(imp, x="kenaikan_deviance", y="label", color="kelompok", orientation="h", color_discrete_map=group_colors,
                 labels={"kenaikan_deviance": "Kenaikan deviance saat diacak", "label": "", "kelompok": "Kelompok"},
                 title="10 fitur paling berpengaruh pada XGBoost Poisson")
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(base_layout(fig, 420), use_container_width=True)

    fc = d["forecast"][d["forecast"]["province"].isin(provinces)]
    if len(fc):
        st.subheader(f"Estimasi minggu {fc['target_week_start'].iloc[0]:%d-%m-%Y}",
                     help="Memakai cuaca minggu terakhir yang tersedia, bukan prakiraan cuaca.")
        fig = px.scatter_map(fc, lat="grid_latitude", lon="grid_longitude", size=fc["prediksi"].clip(lower=0.05),
                             color="prediksi", color_continuous_scale=ORANGE_SCALE, size_max=20, zoom=3.6,
                             center={"lat": -2.5, "lon": 113}, map_style="carto-positron", hover_name="province",
                             hover_data={"prediksi": ":.1f", "hotspot_count_week": True},
                             labels={"prediksi": "Estimasi deteksi", "hotspot_count_week": "Deteksi minggu terakhir"})
        st.plotly_chart(base_layout(fig, 460).update_layout(margin=dict(t=8)), use_container_width=True)

with st.expander("Catatan data dan batasan"):
    st.markdown(
        "- Hotspot adalah piksel dengan anomali suhu permukaan, bukan kebakaran yang terkonfirmasi.\n"
        "- Analisis antartahun memakai sensor MODIS saja karena NOAA-20 (VIIRS) baru tercatat sejak Februari 2022.\n"
        "- Arsip SiPongi kosong pada 79 tanggal, termasuk 8 Juli-16 September 2021. Periode itu diperlakukan sebagai "
        "data tidak diketahui, bukan nol.\n"
        "- Korelasi cuaca dan hotspot tidak membuktikan sebab-akibat.\n"
        "- Prediksi adalah perkiraan jumlah deteksi, bukan kepastian terjadinya kebakaran.")
