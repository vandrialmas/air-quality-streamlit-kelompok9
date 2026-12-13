"""Interactive, offline-ready hourly CO & NOx forecasting dashboard for Kelompok 9 (v3 Pro)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from air_data import FEATURES, GT_FEATURES, SENSOR_FEATURES, TARGET_UNITS, TARGETS, official_csv, read_data
from dashboard_ui import COLORS, figure, heading, hero, history_chart, number, prediction_chart, show, styles
from fuzzy_system import (ACTIONS, CO_CENTERS, GRID, LEVELS, NOX_CENTERS, OUT_CENTERS,
                          RULE_MATRIX, fuzzy_detail, memberships)
from inference import DEFAULT, forecast, load_run
from train import MODELS, run

st.set_page_config(page_title="CO & NOx Forecast · Kelompok 9", page_icon="🌿", layout="wide")
styles()
PAGES = ["Ringkasan", "Eksplorasi data", "Seleksi fitur GA", "Optimasi PSO", "Jaringan saraf",
         "Aturan fuzzy", "Prediksi dan simulasi", "Perbandingan model"]
TARGET_KEYS = list(TARGETS)
TARGET_LABELS = {"CO(GT)": "CO(GT) · mg/m³", "NOx(GT)": "NOx(GT) · ppb"}
FEATURE_ROLES = {
    "PT08.S1(CO)": "Sensor MOS oksida timah (respons CO)",
    "PT08.S2(NMHC)": "Sensor MOS titania (respons hidrokarbon/NMHC)",
    "PT08.S3(NOx)": "Sensor MOS oksida tungsten (respons NOx)",
    "PT08.S4(NO2)": "Sensor MOS oksida tungsten (respons NO2)",
    "PT08.S5(O3)": "Sensor MOS oksida indium (respons O3)",
    "T": "Suhu udara (°C)",
    "RH": "Kelembapan relatif (%)",
    "AH": "Kelembapan absolut",
    "CO(GT)": "Ground Truth historis CO (t−L…t−1, tanpa leakage)",
    "C6H6(GT)": "Ground Truth historis Benzena (t−L…t−1, tanpa leakage)",
    "NOx(GT)": "Ground Truth historis NOx (t−L…t−1, tanpa leakage)",
    "NO2(GT)": "Ground Truth historis NO2 (t−L…t−1, tanpa leakage)",
}
directory = Path(st.session_state.get("active_run", DEFAULT))


@st.cache_data(show_spinner=False)
def read_bundle(path):
    root = Path(path)
    return (
        load_run(root),
        {
            "CO(GT)": pd.read_csv(root / "test_predictions_co.csv", parse_dates=["timestamp_target"]),
            "NOx(GT)": pd.read_csv(root / "test_predictions_nox.csv", parse_dates=["timestamp_target"]),
        },
        pd.read_csv(root / "daily.csv", parse_dates=["timestamp"]),
    )


@st.cache_data(show_spinner=False)
def fuzzy_surface_grid():
    co_g = np.linspace(0.0, 12.0, 37)
    nox_g = np.linspace(0.0, 1000.0, 37)
    z = np.zeros((len(nox_g), len(co_g)))
    for r, nv in enumerate(nox_g):
        for c, cv in enumerate(co_g):
            z[r, c] = fuzzy_detail(float(cv), float(nv))[0]
    return co_g, nox_g, z


def results_table(target_result, target_name):
    rows = [{
        "Model": MODELS[key],
        "Fitur": len(model["features"]),
        "MAE": model["test"]["mae"],
        "RMSE": model["test"]["rmse"],
        "R²": model["test"]["r2"],
        "Bias": model["test"]["bias"],
    } for key, model in target_result["models"].items()]
    rows.append({
        "Model": f"Persistensi ({target_name} t−1)",
        "Fitur": 1,
        **{k: target_result["persistence"][v] for k, v in
           [("MAE", "mae"), ("RMSE", "rmse"), ("R²", "r2"), ("Bias", "bias")]},
    })
    return pd.DataFrame(rows)


def guide_panel(title, points, expanded=False):
    with st.expander(f"ℹ️ {title}", expanded=expanded):
        for item in points:
            st.markdown(f"- {item}")


def preview_chart(df, key, target_name, hours=168, chart_key=None):
    first = df.timestamp_target.min()
    data = df[df.timestamp_target < first + pd.Timedelta(hours=hours)]
    unit = TARGET_UNITS[target_name]
    show(prediction_chart(data, [key], MODELS, ylabel=f"{target_name} ({unit})"), key=chart_key)


try:
    info, predictions_map, daily = read_bundle(str(directory))
except (OSError, ValueError, KeyError) as error:
    st.error(f"Artefak eksperimen tidak dapat dimuat. {error}")
    st.stop()

stats = info["data"]
summary = pd.DataFrame(stats["summary"]).set_index("variabel")
co_res = info["targets"]["CO(GT)"]
nox_res = info["targets"]["NOx(GT)"]
co_table = results_table(co_res, "CO(GT)")
nox_table = results_table(nox_res, "NOx(GT)")
is_original = directory.resolve() == DEFAULT.resolve()
source_name = "UCI Air Quality (v3 Residual RNN)" if is_original else "Eksperimen sesi ini"
period = f"{pd.Timestamp(stats['from']):%d %b %Y} – {pd.Timestamp(stats['to']):%d %b %Y}"

st.sidebar.markdown('<div class="brand"><span class="brand-mark">AQ</span><div><b>CO & NOx Forecast</b>'
                    '<br><small>Kelompok 9 · Teknik Elektro ITK</small></div></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed", key="navigation")
st.sidebar.divider()
st.sidebar.caption("SUMBER DATA AKTIF")
st.sidebar.write(source_name)
st.sidebar.caption(f"{period}\n\n12 fitur kandidat (8 sensor + 4 GT historis)\n\n"
                   "Residual Elman RNN + Cosine LR\n\nTarget: CO(GT) [mg/m³] & NOx(GT) [ppb]\n\n"
                   "Horizon +1 jam · Fuzzy Mamdani 2-input")
if not is_original:
    if st.sidebar.button("Kembali ke eksperimen UCI"):
        st.session_state.pop("active_run", None)
        st.session_state.pop("manual_result", None)
        st.rerun()
st.sidebar.link_button("Repositori proyek ↗", "https://github.com/vandrialmas/air-quality-streamlit-kelompok9")

if page == PAGES[0]:
    hero("Prakiraan kualitas udara CO & NOx",
         "Residual Elman RNN dengan Cosine LR, seleksi fitur GA, optimasi 6 hiperparameter PSO, "
         "interval kepercayaan 90%, dan sistem keputusan Fuzzy Mamdani 2-input (CO + NOx).",
         [source_name, period, "12 Fitur (Sensor + GT)", "4 Model × 2 Target", "Fuzzy 2-Input (25 Aturan)"])

    best_co = co_table.loc[co_table.RMSE.idxmin()]
    best_nox = nox_table.loc[nox_table.RMSE.idxmin()]
    cols = st.columns(4)
    cols[0].metric("Jam dataset", f"{stats['rows']:,}", help="Seluruh jam dalam dataset historis UCI.")
    cols[1].metric("Kandidat fitur", f"{len(FEATURES)}", "8 sensor + 4 GT",
                   help="Semua fitur dibatasi hingga t−1 agar bebas data leakage.")
    cols[2].metric("RMSE terbaik CO(GT)", f"{best_co.RMSE:.3f} mg/m³", f"{best_co.Model} · R² {best_co['R²']:.3f}")
    cols[3].metric("RMSE terbaik NOx(GT)", f"{best_nox.RMSE:.1f} ppb", f"{best_nox.Model} · R² {best_nox['R²']:.3f}")

    tab_co, tab_nox = st.tabs(["Prakiraan CO(GT) · mg/m³", "Prakiraan NOx(GT) · ppb"])
    with tab_co:
        left, right = st.columns([2.1, 1])
        with left, st.container(border=True):
            st.subheader("Aktual & prakiraan CO(GT)")
            st.caption("96 jam sejak awal periode uji · GA + RNN & GA + PSO + RNN")
            first_co = predictions_map["CO(GT)"].timestamp_target.min()
            co_sub = predictions_map["CO(GT)"][
                predictions_map["CO(GT)"].timestamp_target < first_co + pd.Timedelta(hours=96)
            ]
            show(prediction_chart(co_sub, ["ga", "hybrid"], MODELS, ylabel="CO(GT) (mg/m³)"), key="home_co")
        with right, st.container(border=True):
            st.subheader("Ringkasan uji CO(GT)")
            st.caption(f"{len(predictions_map['CO(GT)']):,} target identik untuk 4 model + persistensi")
            best_mae = co_table.loc[co_table.MAE.idxmin()]
            st.write(f"**MAE terendah**  \n{best_mae.Model} · {best_mae.MAE:.4f} mg/m³")
            st.write(f"**RMSE terendah**  \n{best_co.Model} · {best_co.RMSE:.4f} mg/m³")
            st.write(f"**R² tertinggi**  \n{co_table.loc[co_table['R²'].idxmax()].Model} · {co_table['R²'].max():.4f}")
            st.button("Coba prakiraan →", on_click=lambda: st.session_state.update(navigation=PAGES[6]),
                      type="primary", width="stretch", key="cta_co")
    with tab_nox:
        left, right = st.columns([2.1, 1])
        with left, st.container(border=True):
            st.subheader("Aktual & prakiraan NOx(GT)")
            st.caption("96 jam sejak awal periode uji · RNN dasar, GA + RNN, dan GA + PSO + RNN")
            first_nox = predictions_map["NOx(GT)"].timestamp_target.min()
            nox_sub = predictions_map["NOx(GT)"][
                predictions_map["NOx(GT)"].timestamp_target < first_nox + pd.Timedelta(hours=96)
            ]
            show(prediction_chart(nox_sub, ["baseline", "ga", "hybrid"], MODELS, ylabel="NOx(GT) (ppb)"), key="home_nox")
        with right, st.container(border=True):
            st.subheader("Ringkasan uji NOx(GT)")
            st.caption(f"{len(predictions_map['NOx(GT)']):,} target identik untuk 4 model + persistensi")
            best_mae_n = nox_table.loc[nox_table.MAE.idxmin()]
            st.write(f"**MAE terendah**  \n{best_mae_n.Model} · {best_mae_n.MAE:.2f} ppb")
            st.write(f"**RMSE terendah**  \n{best_nox.Model} · {best_nox.RMSE:.2f} ppb")
            st.write(f"**R² tertinggi**  \n{nox_table.loc[nox_table['R²'].idxmax()].Model} · {nox_table['R²'].max():.4f}")
            st.button("Bandingkan 4 model →", on_click=lambda: st.session_state.update(navigation=PAGES[7]),
                      type="primary", width="stretch", key="cta_nox")

    st.subheader("Alur pemrosesan sistem")
    st.markdown('<div class="flow"><div>01 · Riwayat 12 kanal<small>8 sensor/cuaca + 4 GT historis (t−L…t−1)</small></div>'
                '<div>02 · GA + PSO<small>Seleksi fitur & 6 hiperparameter RNN</small></div>'
                '<div>03 · Residual RNN<small>Prakiraan CO(GT) & NOx(GT) + PI 90%</small></div>'
                '<div>04 · Fuzzy 2-Input<small>25 aturan Mamdani (CO + NOx → 0–100)</small></div></div>',
                unsafe_allow_html=True)
    guide_panel("Penjelasan ringkas cara membaca halaman Ringkasan", [
        "**Target ganda (+1 jam):** Sistem memprakirakan konsentrasi **CO(GT)** (mg/m³) dan **NOx(GT)** (ppb) satu jam ke depan secara bersamaan.",
        "**12 kandidat fitur bebas leakage:** Terdiri dari 8 kanal sensor MOS/cuaca ditambah 4 kanal Ground Truth historis (`t−L…t−1`), sehingga data pada jam target `t` tidak pernah bocor ke masukan.",
        "**Cara membaca kartu metrik:** Nilai **RMSE** lebih kecil berarti galat prediksi lebih rendah; nilai **R²** mendekati 1 berarti pola naik-turun polutan tertangkap lebih baik.",
        "**Catatan data:** Dataset berasal dari rekaman historis UCI Air Quality (2004–2005), bukan pembacaan sensor *real-time*. Skor Fuzzy 0–100 adalah skala prioritas verifikasi sensor internal proyek (bukan ISPU/AQI).",
    ], expanded=True)

elif page == PAGES[1]:
    heading("Kenali data di balik prakiraan",
            "Statistik nilai teramati sebelum imputasi. Kode −200 dan sel kosong dihitung sebagai data hilang.")
    guide_panel("Penjelasan data, kode −200, dan prinsip anti data leakage", [
        "**Kode hilang (−200):** Pada dataset asli UCI, nilai `−200` menandakan kegagalan pembacaan sensor. Nilai ini diubah menjadi `NaN` agar tidak merusak statistik maupun pelatihan.",
        "**Alasan data dikeluarkan:** Kolom `NMHC(GT)` memiliki 90,2% data hilang (8.443/9.357 jam) sehingga tidak valid diimputasi; 2 kolom kosong ujung CSV UCI dihapus; baris dengan target hilang dikeluarkan dari label evaluasi.",
        "**Pembagian kronologis (70% / 15% / 15%):** Data dibagi berurutan waktu (Latih → Validasi → Uji) tanpa pengacakan acak. Median imputasi dan standardisasi z-score dihitung **hanya dari data latih**.",
        "**Tab Korelasi 12 fitur:** Menunjukkan kolinearitas (korelasi tinggi antar sensor MOS dan GT) yang menjadi dasar mengapa GA dapat menyederhanakan fitur tanpa mengorbankan akurasi.",
    ], expanded=False)
    var = st.selectbox("Variabel", list(summary.index), index=list(summary.index).index("CO(GT)"))
    item = summary.loc[var]
    a, b, c, d = st.columns(4)
    a.metric("Teramati", f"{int(item.observed):,}")
    b.metric("Data hilang", f"{item.missing / stats['rows']:.1%}")
    c.metric("Median", number(item['median'], 2))
    d.metric("Rentang nilai", f"{number(item['min'], 1)} – {number(item['max'], 1)}")
    left, right = st.columns([1.8, 1])
    with left, st.container(border=True):
        st.subheader("Tren harian")
        st.caption("Rata-rata dari pembacaan tersedia; jam yang hilang tidak diisi pada grafik ini.")
        fig = figure(f"Rata-rata {var}")
        fig.add_trace(go.Scatter(x=daily.timestamp, y=daily[var], mode="lines", name=var,
                                 line=dict(color=COLORS[0], width=2), connectgaps=False))
        show(fig)
    with right, st.container(border=True):
        st.subheader("Distribusi pengukuran")
        fig = figure("Jumlah observasi")
        if item['hist']:
            edges = np.asarray(item.edges)
            fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=item['hist'], width=np.diff(edges) * .94,
                                 marker_color=COLORS[0], name=var))
        fig.update_xaxes(title=var)
        show(fig)

    quality, corr_tab, excluded, split, custom = st.tabs([
        "Kelengkapan data", "Korelasi 12 fitur", "Data & fitur tidak digunakan", "Pembagian waktu", "Eksplorasi CSV"
    ])
    with quality:
        missing = (summary.missing / stats['rows'] * 100).sort_values()
        fig = figure("", 420)
        fig.add_trace(go.Bar(x=missing, y=missing.index, orientation="h", marker_color=COLORS[1],
                             text=[f"{v:.1f}%" for v in missing], textposition="outside"))
        fig.update_xaxes(title="Data hilang (%)", range=[0, 112])
        show(fig)
        quality_table = summary[["observed", "missing", "min", "median", "max"]].copy()
        quality_table["hilang (%)"] = summary.missing / stats['rows'] * 100
        st.dataframe(quality_table.round(2), width="stretch")
        st.download_button("Unduh statistik data", quality_table.to_csv(), "kualitas_data.csv", "text/csv")
    with corr_tab:
        if "corr_matrix" in stats and "corr_labels" in stats:
            st.subheader("Matriks korelasi Pearson (12 kandidat fitur)")
            st.caption("Kolinearitas tinggi antar kanal MOS dan Ground Truth menjelaskan mengapa GA dapat memangkas fitur redundan.")
            fig = go.Figure(data=go.Heatmap(
                z=stats["corr_matrix"], x=stats["corr_labels"], y=stats["corr_labels"],
                colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                text=[[f"{v:.2f}" for v in row] for row in stats["corr_matrix"]],
                texttemplate="%{text}", textfont=dict(size=9),
            ))
            fig.update_layout(height=480, margin=dict(l=20, r=20, t=20, b=20), template="plotly_white")
            show(fig, key="eda_corr_heatmap")
        else:
            st.info("Matriks korelasi belum tersedia pada artefak ini.")
    with excluded:
        st.subheader("Kolom yang dikeluarkan sebelum pemodelan")
        st.dataframe(pd.DataFrame(stats["excluded_columns"]), hide_index=True, width="stretch")
        st.subheader("Aturan penyaringan baris & data yang tidak dipakai")
        for rule in stats["excluded_data_rules"]:
            st.markdown(f"- {rule}")
        st.subheader("12 kandidat fitur yang dimasukkan (Sensor + Ground Truth historis)")
        cand_rows = [{
            "Fitur": f,
            "Kelompok": "Ground Truth historis (t−L…t−1)" if f in GT_FEATURES else "Sensor MOS / Cuaca",
            "Keterangan": FEATURE_ROLES.get(f, ""),
        } for f in FEATURES]
        st.dataframe(pd.DataFrame(cand_rows), hide_index=True, width="stretch")
    with split:
        t_split = st.radio("Target pembagian", TARGET_KEYS, format_func=TARGET_LABELS.get, horizontal=True)
        split_table = pd.DataFrame(info["targets"][t_split]["splits"]).T.rename(
            index={"train": "Latih · 70%", "val": "Validasi · 15%", "test": "Uji · 15%"},
            columns={"from": "Mulai", "to": "Selesai", "hours": "Jam",
                     "observed_target": f"{t_split} teramati", "n": "Target layak"},
        )
        st.dataframe(split_table, width="stretch")
        st.caption("Urutan waktu dipertahankan. Median dan standardisasi dipelajari hanya dari data latih. "
                   "Label target hilang dikeluarkan; seluruh fitur (termasuk GT historis) berakhir pada t−1.")
    with custom:
        uploaded = st.file_uploader("CSV UCI atau CSV dengan timestamp ISO", type="csv", key="eda_csv")
        if uploaded is not None:
            try:
                df = read_data(BytesIO(uploaded.getvalue()), [], require_contiguous=False)
                st.caption("Berkas eksplorasi ini tidak mengganti eksperimen aktif.")
                st.dataframe(df.describe().T.assign(hilang=df.isna().sum()), width="stretch")
                column = st.selectbox("Kolom dari berkas", df.columns)
                st.line_chart(df[[column]].asfreq("h"))
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

elif page == PAGES[2]:
    heading("Seleksi fitur dengan GA",
            "Algoritma genetika menyeleksi subset optimal dari 12 kandidat fitur (8 sensor/cuaca + 4 GT historis).")
    guide_panel("Penjelasan Algoritma Genetika (GA) & fitur yang tidak digunakan", [
        "**Tujuan GA:** Mencari kombinasi fitur paling informatif dari 12 kanal kandidat dengan kromosom biner 12-bit (`1` = dipakai, `0` = tidak dipakai).",
        "**Fungsi fitness:** `RMSE validasi + penalti × (k / 12)` (semakin kecil semakin baik). Penalti ini mencegah model menyimpan fitur yang kontribusinya tipis atau redundan.",
        "**Arti fitur tidak digunakan:** Fitur di tabel kanan bukan berarti tidak berguna secara fisik, melainkan **kolinear/redundan** dengan fitur terpilih lain sehingga penambahannya tidak menurunkan RMSE validasi melampaui penalti kompleksitas.",
        "**Pembanding adil:** Seluruh 12 fitur tetap digunakan pada model pembanding **RNN dasar** dan **PSO + RNN**.",
    ], expanded=False)
    t_name = st.radio("Target seleksi fitur", TARGET_KEYS, format_func=TARGET_LABELS.get, horizontal=True)
    tres = info["targets"][t_name]
    unit = tres["unit"]
    selected_feats = tres["models"]["hybrid"]["features"]
    unselected_feats = tres["models"]["hybrid"]["unselected_features"]
    ga_cfg = info["ga_config"]

    a, b, c, d = st.columns(4)
    a.metric("Kandidat fitur", len(FEATURES))
    b.metric("Fitur terpilih", len(selected_feats))
    c.metric("Fitur tidak dipakai", len(unselected_feats))
    d.metric("Seed pencarian", len(tres["ga"]))

    with st.container(border=True):
        st.subheader(f"Perkembangan fitness terbaik ({t_name})")
        show(history_chart(tres["ga"], "Generasi", f"Fitness ({unit})"))
    st.dataframe([{
        "Seed": g["seed"],
        "Fitness": round(g["fitness"], 4),
        "Jumlah fitur": len(g["features"]),
        "Fitur terpilih": ", ".join(g["features"]),
        "Evaluasi": len(g["candidates"]),
        "Pelatihan baru": g["new_fits"],
    } for g in tres["ga"]], hide_index=True, width="stretch")

    fa_df = pd.DataFrame(tres.get("feature_analysis", []))
    left, right = st.columns(2)
    with left:
        st.subheader("Fitur terpilih (dipakai GA + RNN & Hibrida)")
        if not fa_df.empty:
            st.dataframe(fa_df[fa_df["terpilih"]][["fitur", "kelompok", "korelasi_target", "penjelasan"]],
                         hide_index=True, width="stretch")
        else:
            st.dataframe([{"Kanal": name, "Peran": FEATURE_ROLES.get(name, "")} for name in selected_feats],
                         hide_index=True, width="stretch")
    with right:
        st.subheader("Fitur tidak digunakan oleh model GA / Hibrida")
        if not fa_df.empty:
            st.dataframe(fa_df[~fa_df["terpilih"]][["fitur", "kelompok", "korelasi_target", "penjelasan"]],
                         hide_index=True, width="stretch")
        else:
            st.dataframe([{"Kanal": name, "Alasan": "Redundan / kalah oleh penalti kompleksitas GA."}
                          for name in unselected_feats], hide_index=True, width="stretch")

    st.caption(
        f"Konfigurasi GA: populasi {ga_cfg['population']}, {ga_cfg['generations']} generasi, "
        f"turnamen k={ga_cfg['tournament_k']}, crossover {ga_cfg['crossover_rate']}, "
        f"mutasi per bit {ga_cfg['mutation_rate']}, elitisme {ga_cfg['elitism']}. "
        "Fitur yang tidak dipilih GA tetap dipakai pada model pembanding RNN dasar dan PSO + RNN (12 fitur)."
    )

elif page == PAGES[3]:
    heading("Optimasi hiperparameter dengan PSO",
            "Kawanan partikel mengeksplorasi 6 hiperparameter RNN: panjang riwayat, unit, learning rate, dropout, batch size, dan L2.")
    guide_panel("Penjelasan 6 hiperparameter RNN & parameter internal PSO", [
        "**6 hiperparameter yang dioptimasi:** `length` (panjang jendela riwayat 4/6/8 jam), `units` (jumlah neuron tersembunyi `tanh`), `lr` (laju belajar Adam), `dropout` (regularisasi acak), `batch_size` (ukuran mini-batch), dan `l2` (penalti bobot untuk mencegah overfitting).",
        "**Parameter internal PSO:** Bobot inersia (`w = 0,65`) menjaga momentum partikel, `c1 = 1,40` menarik partikel ke posisi terbaik pribadinya (*pbest*), `c2 = 1,40` menarik ke solusi terbaik kawanan (*gbest*), dan `v_max = 0,35` membatasi lonjakan kecepatan.",
        "**Anti-leakage evaluasi:** Seluruh fitness PSO dihitung murni pada himpunan **Validasi**, bukan pada himpunan Uji.",
    ], expanded=False)
    c1, c2 = st.columns(2)
    t_name = c1.radio("Target", TARGET_KEYS, format_func=TARGET_LABELS.get, horizontal=True, key="pso_target")
    choice = c2.radio("Ruang fitur", ["Hasil GA", "Seluruh 12 kanal"], horizontal=True, key="pso_space")
    tres = info["targets"][t_name]
    unit = tres["unit"]
    logs = tres["pso_ga" if choice == "Hasil GA" else "pso_full"]
    pso_cfg = info["pso_config"]

    with st.container(border=True):
        st.subheader(f"Konvergensi pencarian PSO ({t_name} · {choice})")
        show(history_chart(logs, "Iterasi", f"RMSE validasi terbaik ({unit})"))

    st.subheader("Hasil hiperparameter terbaik per seed")
    st.dataframe([{
        "Seed": g["seed"],
        "length (jam)": g["parameters"]["length"],
        "units": g["parameters"]["units"],
        "lr": g["parameters"]["lr"],
        "dropout": g["parameters"]["dropout"],
        "batch_size": g["parameters"]["batch_size"],
        "l2": g["parameters"]["l2"],
        f"RMSE val ({unit})": round(g["fitness"], 4),
    } for g in logs], hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Ruang pencarian 6 hiperparameter RNN")
        space = pso_cfg["search_space"]
        st.dataframe(pd.DataFrame([
            {"Hiperparameter": "length (panjang jendela)", "Rentang / Nilai": str(space["length"]), "Skala": "Diskrit (jam)"},
            {"Hiperparameter": "units (unit tersembunyi)", "Rentang / Nilai": str(space["units"]), "Skala": "Diskrit (tanh)"},
            {"Hiperparameter": "lr (learning rate Adam)", "Rentang / Nilai": f"{space['lr'][0]} – {space['lr'][1]}", "Skala": "Logaritmik"},
            {"Hiperparameter": "dropout", "Rentang / Nilai": f"{space['dropout'][0]} – {space['dropout'][1]}", "Skala": "Linear"},
            {"Hiperparameter": "batch_size", "Rentang / Nilai": str(space["batch_size"]), "Skala": "Diskrit"},
            {"Hiperparameter": "l2 (regularisasi bobot)", "Rentang / Nilai": f"{space['l2'][0]} – {space['l2'][1]}", "Skala": "Logaritmik"},
        ]), hide_index=True, width="stretch")
    with right, st.container(border=True):
        st.subheader("Parameter internal algoritma PSO")
        st.dataframe(pd.DataFrame([
            {"Parameter PSO": "Jumlah partikel", "Nilai": str(pso_cfg["particles"])},
            {"Parameter PSO": "Jumlah iterasi", "Nilai": str(pso_cfg["iterations"])},
            {"Parameter PSO": "Bobot inersia (w)", "Nilai": str(pso_cfg["inertia_w"])},
            {"Parameter PSO": "Koefisien kognitif (c1)", "Nilai": str(pso_cfg["cognitive_c1"])},
            {"Parameter PSO": "Koefisien sosial (c2)", "Nilai": str(pso_cfg["social_c2"])},
            {"Parameter PSO": "Batas kecepatan (v_max)", "Nilai": str(pso_cfg["v_max"])},
            {"Parameter PSO": "Seed acak", "Nilai": str(pso_cfg["seeds"])},
        ]), hide_index=True, width="stretch")
    st.caption("Fitness PSO dievaluasi murni pada data validasi (bukan data uji) untuk mencegah kebocoran evaluasi.")

elif page == PAGES[4]:
    heading("Di dalam jaringan saraf (Residual Elman RNN)",
            "Residual Elman RNN memadukan memori rekuren tanh dengan skip-connection linear t−1 dan Cosine LR decay.")
    guide_panel("Penjelasan arsitektur Residual Elman RNN & cara membaca kurva belajar", [
        "**Residual Elman RNN:** Memadukan lapisan rekuren `tanh` (mempelajari pola urutan jam `t−L…t−1`) dengan *linear skip-connection* langsung dari pembacaan terakhir `t−1` agar prediksi tetap stabil terhadap pergeseran level musiman.",
        "**Cosine Annealing LR:** Laju belajar diturunkan halus mengikuti kurva kosinus hingga 10% dari nilai awal untuk konvergensi yang stabil.",
        "**Kurva pembelajaran:** Garis vertikal putus-putus menandai **epoch checkpoint terbaik** berdasarkan MSE validasi terendah (*early stopping* mencegah *overfitting*).",
    ], expanded=False)
    c1, c2 = st.columns(2)
    t_name = c1.radio("Target", TARGET_KEYS, format_func=TARGET_LABELS.get, horizontal=True, key="nn_target")
    key = c2.selectbox("Model", list(MODELS), format_func=MODELS.get, index=3)
    tres = info["targets"][t_name]
    unit = tres["unit"]
    model = tres["models"][key]
    p = model["params"]
    st.caption(
        f"{p['length']} jam × {len(model['features'])} kanal → {p['units']} unit tanh + skip linear → {t_name} t+1. "
        f"lr={p['lr']} (Cosine decay) · dropout={p['dropout']} · batch_size={p['batch_size']} · l2={p['l2']} · "
        f"checkpoint epoch {model['best_epoch']}."
    )
    for col, label, value in zip(st.columns(3), [f"MAE uji ({unit})", f"RMSE uji ({unit})", "R² uji"],
                                 [model["test"]["mae"], model["test"]["rmse"], model["test"]["r2"]]):
        col.metric(label, number(value))
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Kurva pembelajaran")
        h = pd.DataFrame(model["history"])
        fig = figure("MSE pada target baku")
        for col, label, color in [("train_mse_z", "Latih", COLORS[0]), ("val_mse_z", "Validasi", COLORS[2])]:
            fig.add_trace(go.Scatter(x=h.epoch, y=h[col], name=label, line=dict(color=color)))
        fig.add_vline(x=model["best_epoch"], line_dash="dot", line_color="#718192")
        fig.update_xaxes(title="Epoch")
        show(fig)
    with right, st.container(border=True):
        st.subheader(f"Aktual & prakiraan {t_name} · 7 hari awal")
        preview_chart(predictions_map[t_name], key, t_name, 168, chart_key=f"nn_{t_name}_{key}")

elif page == PAGES[5]:
    heading("Aturan fuzzy Mamdani (CO + NOx)",
            "Dua puluh lima aturan Mamdani (5×5) menggabungkan prakiraan CO(GT) dan NOx(GT) menjadi prioritas verifikasi sensor.")
    st.caption("Skor 0–100 memakai skala internal proyek untuk prioritas verifikasi sensor, bukan AQI/ISPU.")
    guide_panel("Penjelasan Sistem Fuzzy Mamdani 2-Input (CO + NOx)", [
        "**4 tahap Mamdani:** (1) *Fuzzifikasi* nilai `CO(GT)` dan `NOx(GT)` ke 5 himpunan segitiga (*Rendah* s.d. *Sangat tinggi*), (2) *Inferensi* 25 aturan (5×5) memakai operator `AND = min`, (3) *Agregasi* memakai `max`, dan (4) *Defuzzifikasi* metode **Centroid** pada 201 titik grid (0–100).",
        "**Cara membaca Heatmap 2D:** Warna makin merah menandakan skor prioritas makin tinggi. Tanda bintang hitam menunjukkan posisi kombinasi `(CO, NOx)` dari slider saat ini.",
        "**Aturan konservatif:** Jika salah satu polutan tinggi atau keduanya meningkat bersamaan, prioritas verifikasi dinaikkan untuk mencegah lonjakan polusi terlewat.",
        "**Batasan:** Skor 0–100 adalah indikator prioritas verifikasi sensor internal proyek, bukan standar resmi ISPU/AQI.",
    ], expanded=False)
    s1, s2 = st.columns(2)
    co_val = s1.slider("CO(GT) untuk memeriksa aturan (mg/m³)", 0.0, 12.0, 3.0, 0.1)
    nox_val = s2.slider("NOx(GT) untuk memeriksa aturan (ppb)", 0.0, 1000.0, 200.0, 10.0)
    score, idx, deg_co, deg_nox, rule_act, _out_strength, agg = fuzzy_detail(co_val, nox_val)

    a, b = st.columns(2)
    a.metric("Skor pemantauan", f"{score:.2f} / 100")
    b.metric("Prioritas verifikasi", LEVELS[idx])

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.subheader("Keanggotaan CO(GT)")
        x_co = np.linspace(0, 12, 181)
        fig = figure("Derajat keanggotaan", 280)
        for i, vals in enumerate(memberships(x_co, CO_CENTERS).T):
            fig.add_trace(go.Scatter(x=x_co, y=vals, name=LEVELS[i]))
        fig.add_vline(x=co_val, line_dash="dot")
        fig.update_xaxes(title="CO (mg/m³)")
        show(fig, key="fuzzy_co_mf")
    with c2, st.container(border=True):
        st.subheader("Keanggotaan NOx(GT)")
        x_nox = np.linspace(0, 1000, 201)
        fig = figure("Derajat keanggotaan", 280)
        for i, vals in enumerate(memberships(x_nox, NOX_CENTERS).T):
            fig.add_trace(go.Scatter(x=x_nox, y=vals, name=LEVELS[i]))
        fig.add_vline(x=nox_val, line_dash="dot")
        fig.update_xaxes(title="NOx (ppb)")
        show(fig, key="fuzzy_nox_mf")
    with c3, st.container(border=True):
        st.subheader("Agregasi & centroid")
        fig = figure("Derajat keanggotaan", 280)
        for i, vals in enumerate(memberships(GRID, OUT_CENTERS).T):
            fig.add_trace(go.Scatter(x=GRID, y=vals, name=LEVELS[i], opacity=0.4))
        fig.add_trace(go.Scatter(x=GRID, y=agg, name="Agregasi", fill="tozeroy", line=dict(color=COLORS[0])))
        fig.add_vline(x=score, line_dash="dot")
        fig.update_xaxes(title="Skor prioritas (0–100)")
        show(fig, key="fuzzy_agg")

    surf_col, mat_col = st.columns([1.15, 1.35])
    with surf_col, st.container(border=True):
        st.subheader("Permukaan keputusan 2D (CO × NOx)")
        co_g, nox_g, z_surf = fuzzy_surface_grid()
        fig_s = go.Figure(data=go.Heatmap(
            x=co_g, y=nox_g, z=z_surf, colorscale="YlOrRd", zmin=0, zmax=100,
            colorbar=dict(title="Skor"),
        ))
        fig_s.add_trace(go.Scatter(
            x=[co_val], y=[nox_val], mode="markers", name="Posisi slider",
            marker=dict(color="#0f172a", size=13, symbol="star", line=dict(color="white", width=1.5)),
        ))
        fig_s.update_layout(height=340, margin=dict(l=16, r=16, t=20, b=20), template="plotly_white",
                            xaxis_title="CO(GT) (mg/m³)", yaxis_title="NOx(GT) (ppb)")
        show(fig_s, key="fuzzy_surface_2d")
    with mat_col, st.container(border=True):
        st.subheader("Matriks 25 aturan Mamdani (CO × NOx)")
        matrix_df = pd.DataFrame(
            [[LEVELS[RULE_MATRIX[i][j]] for j in range(5)] for i in range(5)],
            index=[f"CO: {lvl}" for lvl in LEVELS],
            columns=[f"NOx: {lvl}" for lvl in LEVELS],
        )
        st.dataframe(matrix_df, width="stretch")

    active_rows = []
    for i in range(5):
        for j in range(5):
            if rule_act[i, j] > 0:
                out_i = RULE_MATRIX[i][j]
                active_rows.append({
                    "Jika CO": LEVELS[i],
                    "Dan NOx": LEVELS[j],
                    "Maka prioritas": LEVELS[out_i],
                    "Aktivasi (min)": round(float(rule_act[i, j]), 4),
                    "Tindak lanjut": ACTIONS[out_i],
                })
    st.subheader("Aturan yang aktif pada masukan saat ini")
    st.dataframe(pd.DataFrame(active_rows), hide_index=True, width="stretch")
    st.info(ACTIONS[idx])

elif page == PAGES[6]:
    heading("Coba prakiraan CO & NOx satu jam ke depan",
            "Pilih model, ubah nilai sensor atau unggah CSV, lalu lihat prakiraan CO(GT), NOx(GT), interval kepercayaan 90%, dan prioritas Fuzzy.")
    guide_panel("Panduan simulasi prakiraan & arti Interval Kepercayaan 90%", [
        "**Pemilih 4 model:** Kamu dapat membandingkan langsung hasil prakiraan `CO(GT)`, `NOx(GT)`, dan skor Fuzzy dari **RNN dasar**, **GA + RNN**, **PSO + RNN**, dan **GA + PSO + RNN** pada masukan yang sama.",
        "**Interval Kepercayaan 90% (PI 90%):** Batang galat / pita bayangan pada grafik menunjukkan rentang ketidakpastian `±1,645 × RMSE validasi` (dibatasi `≥ 0`), membantu menilai batas atas potensi lonjakan polutan.",
        "**Syarat masukan valid:** Timestamp harus berurutan tiap 1 jam penuh tanpa zona waktu; nilai hilang ditulis `−200` atau dikosongkan. Jika `<4` jam terakhir tidak lengkap, sistem otomatis memberi status **Data kurang**.",
    ], expanded=False)
    model_choice = st.radio("Model inferensi aktif", list(MODELS), format_func=MODELS.get, index=3, horizontal=True,
                            key="infer_model_key")
    req_len = max(co_res["models"][model_choice]["params"]["length"],
                  nox_res["models"][model_choice]["params"]["length"])
    st.caption(f"Model: **{MODELS[model_choice]}** · Minimal {req_len} jam berurutan · "
               "−200 atau sel kosong untuk nilai hilang · Interval kepercayaan 90% dihitung dari RMSE validasi.")
    manual, batch, training = st.tabs(["Input manual", "Unggah CSV", "Pelatihan ulang"])
    with manual:
        st.caption("Contoh di bawah berasal dari periode uji eksperimen aktif (12 kanal lengkap). Edit nilai lalu hitung ulang.")
        sample = pd.read_csv(directory / "contoh_sensor.csv")
        edited = st.data_editor(sample, hide_index=True, width="stretch",
                                key=f"manual_{directory.name}_{info['source_sha256'][:10]}")
        signature = sha256((str(directory) + model_choice + edited.to_csv(index=False)).encode()).hexdigest()
        if st.button("Hitung prakiraan", type="primary", key="predict_manual"):
            st.session_state.pop("manual_result", None)
            try:
                out_df = forecast(edited, directory, model_key=model_choice)
                st.session_state["manual_result"] = (signature, out_df.iloc[-1])
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))
        saved = st.session_state.get("manual_result")
        if saved and saved[0] == signature:
            row = saved[1]
            if pd.isna(row.CO_mg_m3) or pd.isna(row.NOx_ppb):
                st.warning(row.tindak_lanjut)
            else:
                a, b, c = st.columns(3)
                a.metric("Prakiraan CO(GT)", f"{row.CO_mg_m3:.3f} mg/m³",
                         f"PI 90%: {row.CO_low:.2f} – {row.CO_high:.2f}")
                b.metric("Prakiraan NOx(GT)", f"{row.NOx_ppb:.1f} ppb",
                         f"PI 90%: {row.NOx_low:.0f} – {row.NOx_high:.0f}")
                c.metric("Skor Fuzzy (CO + NOx)", f"{row.skor:.2f} / 100", row.prioritas)
                st.success(f"{row.timestamp_target} · {MODELS[model_choice]} · {row.prioritas}. {row.tindak_lanjut}")

                hist_df = edited.copy()
                hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
                g1, g2 = st.columns(2)
                with g1, st.container(border=True):
                    st.subheader("Grafik CO(GT) setelah forecasting")
                    fig_co = figure("CO(GT) (mg/m³)", 290)
                    if "CO(GT)" in hist_df.columns:
                        fig_co.add_trace(go.Scatter(
                            x=hist_df["timestamp"], y=hist_df["CO(GT)"].replace(-200, np.nan),
                            mode="lines+markers", name="Riwayat CO(GT)", line=dict(color="#293d50", width=2)
                        ))
                    fig_co.add_trace(go.Scatter(
                        x=[row.timestamp_target], y=[row.CO_mg_m3], mode="markers",
                        name="Prakiraan CO(t+1) ± PI 90%",
                        error_y=dict(type="data", symmetric=False,
                                     array=[row.CO_high - row.CO_mg_m3],
                                     arrayminus=[row.CO_mg_m3 - row.CO_low], color=COLORS[0]),
                        marker=dict(color=COLORS[0], size=12, symbol="star"),
                    ))
                    fig_co.update_xaxes(title="Waktu")
                    show(fig_co, key="manual_co_chart")
                with g2, st.container(border=True):
                    st.subheader("Grafik NOx(GT) setelah forecasting")
                    fig_nox = figure("NOx(GT) (ppb)", 290)
                    if "NOx(GT)" in hist_df.columns:
                        fig_nox.add_trace(go.Scatter(
                            x=hist_df["timestamp"], y=hist_df["NOx(GT)"].replace(-200, np.nan),
                            mode="lines+markers", name="Riwayat NOx(GT)", line=dict(color="#293d50", width=2)
                        ))
                    fig_nox.add_trace(go.Scatter(
                        x=[row.timestamp_target], y=[row.NOx_ppb], mode="markers",
                        name="Prakiraan NOx(t+1) ± PI 90%",
                        error_y=dict(type="data", symmetric=False,
                                     array=[row.NOx_high - row.NOx_ppb],
                                     arrayminus=[row.NOx_ppb - row.NOx_low], color=COLORS[2]),
                        marker=dict(color=COLORS[2], size=12, symbol="star"),
                    ))
                    fig_nox.update_xaxes(title="Waktu")
                    show(fig_nox, key="manual_nox_chart")
        elif saved:
            st.info("Masukan atau model berubah. Klik Hitung prakiraan untuk memperbarui hasil.")

    with batch:
        st.download_button("Unduh contoh CSV", (directory / "contoh_sensor.csv").read_bytes(),
                           "contoh_sensor.csv", "text/csv")
        csv = st.file_uploader("Riwayat per jam", type="csv")
        if csv is not None:
            try:
                out = forecast(BytesIO(csv.getvalue()), directory, model_key=model_choice)
                a, b, c = st.columns(3)
                a.metric("Jendela prediksi", len(out))
                b.metric("CO tersedia", f"{out.CO_mg_m3.notna().sum()} / {len(out)}")
                c.metric("NOx tersedia", f"{out.NOx_ppb.notna().sum()} / {len(out)}")
                st.dataframe(out, hide_index=True, width="stretch")
                if len(out) > 1:
                    g1, g2 = st.columns(2)
                    with g1:
                        st.subheader("Grafik prakiraan CO(GT) + PI 90%")
                        fig_bco = figure("CO(GT) (mg/m³)", 290)
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_high"],
                                                     line=dict(width=0), showlegend=False))
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_low"],
                                                     fill="tonexty", fillcolor="rgba(21,155,130,0.16)",
                                                     line=dict(width=0), name="PI 90%"))
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_mg_m3"],
                                                     mode="lines+markers", name="CO(GT)", line=dict(color=COLORS[0])))
                        show(fig_bco, key="batch_co_chart")
                    with g2:
                        st.subheader("Grafik prakiraan NOx(GT) + PI 90%")
                        fig_bnox = figure("NOx(GT) (ppb)", 290)
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_high"],
                                                      line=dict(width=0), showlegend=False))
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_low"],
                                                      fill="tonexty", fillcolor="rgba(219,148,65,0.18)",
                                                      line=dict(width=0), name="PI 90%"))
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_ppb"],
                                                      mode="lines+markers", name="NOx(GT)", line=dict(color=COLORS[2])))
                        show(fig_bnox, key="batch_nox_chart")
                st.download_button("Unduh hasil prediksi CO & NOx", out.to_csv(index=False),
                                   "prakiraan_CO_NOx.csv", "text/csv")
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

    with training:
        st.write("Latih kembali keempat model untuk target CO(GT) dan NOx(GT) dengan prosedur yang sama.")
        st.caption("Data CSV harus memiliki 12 kandidat fitur (8 sensor/cuaca + 4 GT). Tanpa unggahan, data UCI resmi diunduh.")
        training_csv = st.file_uploader("Data latih alternatif (opsional)", type="csv")
        ready = st.checkbox("Saya siap menjalankan pelatihan", key="training_ready")
        if st.button("Latih 4 model × 2 target", disabled=not ready):
            try:
                with st.spinner("Melatih 4 model untuk CO(GT) dan NOx(GT)..."):
                    raw = training_csv.getvalue() if training_csv else official_csv(Path(".cache") / "AirQualityUCI.csv")
                    data = read_data(BytesIO(raw), FEATURES)
                    temp = TemporaryDirectory(prefix="aq-run-")
                    active = run(data, Path(temp.name) / "session", sha256(raw).hexdigest())
                    st.session_state["run_temp"] = temp
                    st.session_state["active_run"] = str(active)
                    st.session_state.pop("manual_result", None)
                st.rerun()
            except (OSError, ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

else:
    heading("Perbandingan 4 model (CO & NOx)",
            "Evaluasi adil keempat model (RNN dasar, GA + RNN, PSO + RNN, GA + PSO + RNN) ditambah pembanding Persistensi.")
    guide_panel("Penjelasan metrik evaluasi & cara membaca perbandingan 4 model", [
        "**MAE (Mean Absolute Error):** Rata-rata selisih absolut antara prediksi dan aktual (satuan sama dengan target; makin kecil makin baik).",
        "**RMSE (Root Mean Squared Error):** Memberi bobot lebih berat pada kesalahan besar/lonjakan ekstrem (makin kecil makin baik).",
        "**R² (Koefisien Determinasi):** Proporsi variasi data aktual yang berhasil dijelaskan model (mendekati `1,0` makin baik).",
        "**Bias:** Rata-rata `(prediksi − aktual)`. Nilai positif berarti cenderung menaksir lebih tinggi (*over-predict*), negatif berarti lebih rendah (*under-predict*); mendekati `0` paling seimbang.",
        "**Persistensi:** Model pembanding naif yang mengasumsikan nilai jam `t` sama dengan jam `t−1`. Model ML dianggap berhasil bila mengungguli Persistensi pada target uji yang identik.",
    ], expanded=False)
    with st.expander("Ringkasan berdampingan CO(GT) vs NOx(GT)", expanded=False):
        s_co, s_nox = st.columns(2)
        with s_co:
            st.markdown("**CO(GT) · mg/m³**")
            st.dataframe(co_table.round(4), hide_index=True, width="stretch")
        with s_nox:
            st.markdown("**NOx(GT) · ppb**")
            st.dataframe(nox_table.round(4), hide_index=True, width="stretch")

    t_name = st.radio("Target evaluasi", TARGET_KEYS, format_func=TARGET_LABELS.get, horizontal=True, key="cmp_target")
    unit = TARGET_UNITS[t_name]
    table = co_table if t_name == "CO(GT)" else nox_table
    predictions = predictions_map[t_name]

    metric = st.radio("Metrik peringkat", ["MAE", "RMSE"], horizontal=True)
    ranked = table.sort_values(metric)
    left, right = st.columns([1.05, 1.5])
    with left, st.container(border=True):
        st.subheader(f"Peringkat {t_name} berdasarkan {metric}")
        fig = figure("", 310)
        fmt = "{:.3f}" if t_name == "CO(GT)" else "{:.2f}"
        fig.add_trace(go.Bar(y=ranked.Model, x=ranked[metric], orientation="h",
                             marker_color=[COLORS[0]] + ["#b0c4ce"] * (len(ranked) - 1),
                             text=[fmt.format(v) for v in ranked[metric]], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title=f"{metric} ({unit})", range=[0, ranked[metric].max() * 1.32])
        show(fig, key=f"rank_{t_name}_{metric}")
    with right, st.container(border=True):
        st.subheader(f"Hasil uji 4 model + persistensi ({t_name})")
        st.dataframe(table.round(4), hide_index=True, width="stretch")
        st.caption(f"{len(predictions):,} target uji identik. Pemilihan checkpoint dilakukan pada data validasi.")

    st.subheader(f"Grafik perbandingan 4 model pada periode uji ({t_name})")
    selected = st.multiselect("Kurva model", list(MODELS) + ["persistensi"], default=list(MODELS),
                              format_func=lambda k: MODELS.get(k, "Persistensi"), key="compare_models")
    first, last = predictions.timestamp_target.min(), predictions.timestamp_target.max()
    dates = st.date_input("Periode grafik", value=(first.date(), min(first + pd.Timedelta(days=6), last).date()),
                          min_value=first.date(), max_value=last.date(), key="comparison_dates")
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        start, end = (pd.Timestamp(dates[0]), pd.Timestamp(dates[1]) + pd.Timedelta(days=1))
        subset = predictions[(predictions.timestamp_target >= start) & (predictions.timestamp_target < end)]
        if subset.empty:
            st.info("Tidak ada target uji yang memenuhi syarat pada periode ini. Pilih tanggal lain.")
        else:
            show(prediction_chart(subset, selected, MODELS, ylabel=f"{t_name} ({unit})"), key=f"cmp_line_{t_name}")
            st.caption(f"{len(subset):,} target ditampilkan. Tabel peringkat tetap menggunakan seluruh periode uji.")
    else:
        st.info("Pilih tanggal awal dan akhir untuk menampilkan grafik.")

    with st.expander("Diagnosis galat model"):
        key = st.selectbox("Model untuk diagnosis", list(MODELS), format_func=MODELS.get, index=3)
        a, b = st.columns(2)
        with a:
            fig = figure(f"Prediksi ({unit})")
            fig.add_trace(go.Scatter(x=predictions.aktual, y=predictions[key], mode="markers", name=MODELS[key],
                                     marker=dict(color=COLORS[0], opacity=0.35, size=5)))
            top = max(predictions.aktual.max(), predictions[key].max())
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], name="Ideal", line=dict(color="#647484", dash="dot")))
            fig.update_xaxes(title=f"Aktual ({unit})")
            show(fig, key=f"diag_sc_{t_name}_{key}")
        with b:
            fig = figure("Jumlah target")
            fig.add_trace(go.Histogram(x=predictions[key] - predictions.aktual, marker_color=COLORS[1],
                                       nbinsx=35, name="Galat"))
            fig.add_vline(x=0, line_dash="dot")
            fig.update_xaxes(title=f"Prediksi − aktual ({unit})")
            show(fig, key=f"diag_hi_{t_name}_{key}")

    pred_file = "test_predictions_co.csv" if t_name == "CO(GT)" else "test_predictions_nox.csv"
    st.download_button(f"Unduh prediksi uji {t_name}", (directory / pred_file).read_bytes(),
                       pred_file, "text/csv")
    st.download_button(f"Unduh metrik 4 model ({t_name})", table.to_csv(index=False),
                       f"metrik_{t_name.split('(')[0].lower()}.csv", "text/csv")

st.markdown('<div class="footnote">TE2514031 · Teknik Elektro ITK · Kelompok 9<br>'
            'Ariyo Arianto · Jhosua George Kamagi · Vandri Afli Navi Almas · Bernadt Jansen Rajagukguk</div>',
            unsafe_allow_html=True)
if is_original:
    st.caption("Sumber: [UCI Air Quality · DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)")
