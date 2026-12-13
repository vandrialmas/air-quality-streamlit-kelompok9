"""Interactive, dual-theme hourly CO & NOx forecasting dashboard for Kelompok 9 (v3 Residual RNN + 6-HP PSO)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from air_data import FEATURES, GT_FEATURES, SENSOR_FEATURES, TARGET_KEYS as TKEY_MAP, TARGET_UNITS, TARGETS, official_csv, read_data
from dashboard_ui import (
    COLORS,
    MODEL_COLORS,
    figure,
    heading,
    hero,
    history_chart,
    number,
    prediction_chart,
    show,
    styles,
    theme_palette,
    top_bar,
)
from fuzzy_system import (
    ACTIONS,
    CO_CENTERS,
    GRID,
    ICONS,
    LEVELS,
    NOX_CENTERS,
    OUT_CENTERS,
    RULE_MATRIX,
    fuzzy_detail,
    memberships,
)
from inference import DEFAULT, MODEL_KEYS, forecast, forecast_four_models, load_run
from train import MODELS, run

st.set_page_config(page_title="CO & NOx Forecast · Kelompok 9", page_icon="🌿", layout="wide")
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "light"
styles()

PAGES = [
    "Ringkasan",
    "Eksplorasi data",
    "Seleksi fitur GA",
    "Optimasi PSO",
    "Jaringan saraf",
    "Aturan fuzzy",
    "Prediksi dan simulasi",
    "Perbandingan model",
]
TARGET_NAMES = list(TARGETS)
TARGET_LABELS = {"CO(GT)": "CO(GT) · mg/m³", "NOx(GT)": "NOx(GT) · ppb"}
FOUR_MODELS = list(MODEL_KEYS)
FEATURE_ROLES = {
    "PT08.S1(CO)": "Sensor MOS oksida timah (respons CO)",
    "PT08.S2(NMHC)": "Sensor MOS titania (respons hidrokarbon/NMHC)",
    "PT08.S3(NOx)": "Sensor MOS oksida tungsten (respons NOx)",
    "PT08.S4(NO2)": "Sensor MOS oksida tungsten (respons NO2)",
    "PT08.S5(O3)": "Sensor MOS oksida indium (respons O3)",
    "T": "Suhu udara (°C)",
    "RH": "Kelembapan relatif (%)",
    "AH": "Kelembapan absolut (g/m³)",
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


def results_table(target_result, target_name, include_persistence=True, include_hyperparams=False):
    rows = []
    for key in FOUR_MODELS:
        model = target_result["models"][key]
        p = model["params"]
        entry = {"key": key, "Model": MODELS[key], "Fitur": len(model["features"])}
        if include_hyperparams:
            entry.update({
                "length": p["length"],
                "units": p["units"],
                "lr": p["lr"],
                "dropout": p["dropout"],
                "batch_size": p.get("batch_size", 128),
                "l2": p.get("l2", 0.0),
            })
        entry.update({
            "MAE": model["test"]["mae"],
            "RMSE": model["test"]["rmse"],
            "R²": model["test"]["r2"],
            "Bias": model["test"]["bias"],
        })
        rows.append(entry)
    if include_persistence:
        pers_entry = {"key": "persistensi", "Model": f"Persistensi ({target_name} t−1)", "Fitur": 1}
        if include_hyperparams:
            pers_entry.update({"length": 1, "units": 0, "lr": np.nan, "dropout": np.nan, "batch_size": np.nan, "l2": np.nan})
        pers_entry.update({
            k: target_result["persistence"][v]
            for k, v in [("MAE", "mae"), ("RMSE", "rmse"), ("R²", "r2"), ("Bias", "bias")]
        })
        rows.append(pers_entry)
    return pd.DataFrame(rows)


def guide_panel(title, points, expanded=False):
    with st.expander(f"ℹ️ {title}", expanded=expanded):
        for item in points:
            st.markdown(f"- {item}")


def preview_chart(df, model_keys, target_name, hours=168, chart_key=None):
    first = df.timestamp_target.min()
    data = df[df.timestamp_target < first + pd.Timedelta(hours=hours)]
    unit = TARGET_UNITS[target_name]
    keys = [model_keys] if isinstance(model_keys, str) else list(model_keys)
    show(prediction_chart(data, keys, MODELS, ylabel=f"{target_name} ({unit})"), key=chart_key)


try:
    info, predictions_map, daily = read_bundle(str(directory))
except (OSError, ValueError, KeyError) as error:
    st.error(f"Artefak eksperimen tidak dapat dimuat. {error}")
    st.stop()

stats = info["data"]
summary = pd.DataFrame(stats["summary"]).set_index("variabel")
co_res = info["targets"]["CO(GT)"]
nox_res = info["targets"]["NOx(GT)"]
co_table_4 = results_table(co_res, "CO(GT)", include_persistence=False)
nox_table_4 = results_table(nox_res, "NOx(GT)", include_persistence=False)
co_table_all = results_table(co_res, "CO(GT)", include_persistence=True)
nox_table_all = results_table(nox_res, "NOx(GT)", include_persistence=True)

is_original = directory.resolve() == DEFAULT.resolve()
source_name = "UCI Air Quality (v3 Residual RNN)" if is_original else "Eksperimen sesi ini"
period = f"{pd.Timestamp(stats['from']):%d %b %Y} – {pd.Timestamp(stats['to']):%d %b %Y}"

st.sidebar.markdown(
    '<div class="brand"><span class="brand-mark">AQ</span><div><b>CO & NOx Forecast</b>'
    "<br><small>Kelompok 9 · Teknik Elektro ITK</small></div></div>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed", key="navigation")
st.sidebar.divider()
st.sidebar.caption("SUMBER DATA AKTIF")
st.sidebar.write(source_name)
st.sidebar.caption(
    f"{period}\n\n"
    "12 fitur kandidat (8 sensor + 4 GT historis)\n\n"
    "Residual Elman RNN + Cosine LR + 6-HP PSO\n\n"
    "Target: CO(GT) [mg/m³] & NOx(GT) [ppb]\n\n"
    "Horizon +1 jam · Fuzzy Mamdani 2-input"
)
if not is_original:
    if st.sidebar.button("Kembali ke eksperimen UCI"):
        st.session_state.pop("active_run", None)
        st.session_state.pop("manual_result", None)
        st.rerun()
st.sidebar.link_button("Repositori proyek ↗", "https://github.com/vandrialmas/air-quality-streamlit-kelompok9")

# Top-of-page bar with Light Mode / Dark Mode toggle button
top_bar(page, source_name)

# ==============================================================================
# PAGE 0: RINGKASAN
# ==============================================================================
if page == PAGES[0]:
    hero(
        "Prakiraan kualitas udara CO & NOx",
        "Residual Elman RNN dengan Cosine LR, seleksi fitur GA, optimasi 6 hiperparameter PSO, "
        "interval kepercayaan 90%, dan sistem keputusan Fuzzy Mamdani 2-input (CO + NOx).",
        [source_name, period, "12 Fitur (Sensor + GT)", "4 Model × 2 Target", "Fuzzy 2-Input (25 Aturan)"],
    )

    best_co = co_table_4.loc[co_table_4.RMSE.idxmin()]
    best_nox = nox_table_4.loc[nox_table_4.RMSE.idxmin()]
    cols = st.columns(4)
    cols[0].metric("Jam dataset", f"{stats['rows']:,}", help="Seluruh jam dalam dataset historis UCI.")
    cols[1].metric(
        "Kandidat fitur",
        f"{len(FEATURES)}",
        "8 sensor + 4 GT",
        delta_color="off",
        help="Semua fitur dibatasi hingga t−1 agar bebas data leakage; NMHC(GT) dikeluarkan karena 90,2% hilang.",
    )
    cols[2].metric(
        "RMSE terbaik CO(GT)",
        f"{best_co.RMSE:.3f} mg/m³",
        f"{best_co.Model} · R² {best_co['R²']:.3f}",
        delta_color="off",
        help=f"Dievaluasi pada {len(predictions_map['CO(GT)']):,} target uji CO(GT) yang identik.",
    )
    cols[3].metric(
        "RMSE terbaik NOx(GT)",
        f"{best_nox.RMSE:.1f} ppb",
        f"{best_nox.Model} · R² {best_nox['R²']:.3f}",
        delta_color="off",
        help=f"Dievaluasi pada {len(predictions_map['NOx(GT)']):,} target uji NOx(GT) yang identik.",
    )

    ctrl1, ctrl2 = st.columns([1.25, 2.15])
    with ctrl1:
        home_hours = st.slider(
            "Durasi pratinjau grafik (jam awal periode uji)",
            min_value=24,
            max_value=240,
            value=96,
            step=24,
            key="home_preview_hours",
        )
    with ctrl2:
        home_models = st.multiselect(
            "Kurva 4 model yang ditampilkan pada grafik CO(GT) & NOx(GT)",
            FOUR_MODELS,
            default=FOUR_MODELS,
            format_func=MODELS.get,
            key="home_preview_models",
        )

    c_left, c_right = st.columns(2)
    with c_left, st.container(border=True):
        st.subheader("Aktual & prakiraan CO(GT)")
        st.caption(f"{home_hours} jam sejak awal periode uji · satuan mg/m³")
        preview_chart(predictions_map["CO(GT)"], home_models, "CO(GT)", home_hours, chart_key="home_co")
    with c_right, st.container(border=True):
        st.subheader("Aktual & prakiraan NOx(GT)")
        st.caption(f"{home_hours} jam sejak awal periode uji · satuan ppb")
        preview_chart(predictions_map["NOx(GT)"], home_models, "NOx(GT)", home_hours, chart_key="home_nox")

    t_left, t_right = st.columns(2)
    with t_left, st.container(border=True):
        st.subheader("Ringkasan 4 model — CO(GT)")
        st.caption(f"{len(predictions_map['CO(GT)']):,} target uji identik · fitur GA: {', '.join(co_res['models']['hybrid']['features'])}")
        st.dataframe(co_table_4.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        st.button(
            "Coba prakiraan →",
            on_click=lambda: st.session_state.update(navigation=PAGES[6]),
            type="primary",
            width="stretch",
            key="cta_co",
        )
    with t_right, st.container(border=True):
        st.subheader("Ringkasan 4 model — NOx(GT)")
        st.caption(f"{len(predictions_map['NOx(GT)']):,} target uji identik · fitur GA: {', '.join(nox_res['models']['hybrid']['features'])}")
        st.dataframe(nox_table_4.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        st.button(
            "Bandingkan 4 model →",
            on_click=lambda: st.session_state.update(navigation=PAGES[7]),
            width="stretch",
            key="cta_nox",
        )

    st.subheader("Alur pemrosesan sistem")
    st.markdown(
        '<div class="flow">'
        "<div>01 · Riwayat 12 kanal<small>8 sensor/cuaca + 4 GT historis (t−L…t−1)</small></div>"
        "<div>02 · GA + PSO<small>Seleksi fitur & 6 hiperparameter RNN</small></div>"
        "<div>03 · Residual RNN<small>Prakiraan CO(GT) & NOx(GT) + PI 90%</small></div>"
        "<div>04 · Fuzzy 2-Input<small>25 aturan Mamdani (CO + NOx → 0–100)</small></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    guide_panel("Penjelasan ringkas cara membaca halaman Ringkasan", [
        "**Target ganda (+1 jam):** Sistem memprakirakan konsentrasi **CO(GT)** (mg/m³) dan **NOx(GT)** (ppb) satu jam ke depan secara bersamaan.",
        "**12 kandidat fitur bebas leakage:** Terdiri dari 8 kanal sensor MOS/cuaca ditambah 4 kanal Ground Truth historis (`t−L…t−1`), sehingga data pada jam target `t` tidak pernah bocor ke masukan.",
        "**Cara membaca kartu metrik:** Nilai **MAE** dan **RMSE** lebih kecil berarti galat prediksi lebih rendah; nilai **R²** mendekati 1 berarti pola naik-turun polutan tertangkap lebih baik.",
        "**Catatan data:** Dataset berasal dari rekaman historis UCI Air Quality (2004–2005). Skor Fuzzy 0–100 adalah skala prioritas verifikasi sensor internal proyek (bukan ISPU/AQI).",
    ], expanded=False)

# ==============================================================================
# PAGE 1: EKSPLORASI DATA
# ==============================================================================
elif page == PAGES[1]:
    heading(
        "Kenali data di balik prakiraan",
        "Statistik nilai teramati sebelum imputasi. Kode −200 dan sel kosong dihitung sebagai data hilang.",
    )
    guide_panel("Penjelasan data, kode −200, dan prinsip anti data leakage", [
        "**Kode hilang (−200):** Pada dataset asli UCI, nilai `−200` menandakan kegagalan pembacaan sensor. Nilai ini diubah menjadi `NaN` agar tidak merusak statistik maupun pelatihan.",
        "**Alasan data dikeluarkan:** Kolom `NMHC(GT)` memiliki 90,2% data hilang (8.443/9.357 jam) sehingga tidak valid diimputasi; 2 kolom kosong ujung CSV UCI dihapus; baris dengan target hilang dikeluarkan dari label evaluasi.",
        "**Pembagian kronologis (70% / 15% / 15%):** Data dibagi berurutan waktu (Latih → Validasi → Uji) tanpa pengacakan acak. Median imputasi dan standardisasi z-score dihitung **hanya dari data latih**.",
        "**Tab Korelasi 12 fitur:** Menunjukkan kolinearitas (korelasi tinggi antar sensor MOS dan GT) yang menjadi dasar mengapa GA dapat menyederhanakan fitur tanpa mengorbankan akurasi.",
    ], expanded=False)

    all_vars = list(summary.index)
    vcol1, vcol2 = st.columns([1.4, 1.4])
    with vcol1:
        var = st.selectbox(
            "Variabel utama",
            all_vars,
            index=all_vars.index("CO(GT)") if "CO(GT)" in all_vars else 0,
            format_func=lambda v: f"{v} · [{summary.loc[v, 'peran']}]" if "peran" in summary.columns else v,
        )
    with vcol2:
        cmp_var = st.selectbox("Bandingkan tren harian dengan variabel kedua", ["(Tanpa pembanding)"] + [v for v in all_vars if v != var])

    item = summary.loc[var]
    a, b, c, d = st.columns(4)
    a.metric("Teramati", f"{int(item.observed):,}")
    b.metric("Data hilang", f"{item.missing / stats['rows']:.1%}")
    c.metric("Median", number(item["median"], 2))
    d.metric("Rentang nilai", f"{number(item['min'], 1)} – {number(item['max'], 1)}")

    if var not in FEATURES:
        st.warning(
            f"**{var} TIDAK DIGUNAKAN dalam pemodelan** ({item.missing / stats['rows']:.1%} data hilang / {int(item.missing):,} jam bernilai −200). "
            "Instrumen NMHC berhenti merekam setelah awal periode kampanye sehingga tidak valid diimputasi."
        )
    else:
        st.info(f"**Peran kanal `{var}`:** {summary.loc[var, 'peran'] if 'peran' in summary.columns else 'Fitur'} — {FEATURE_ROLES.get(var, '')}")

    left, right = st.columns([1.75, 1.05])
    with left, st.container(border=True):
        st.subheader("Tren harian")
        st.caption("Rata-rata dari pembacaan tersedia; jam yang hilang tidak diisi pada grafik ini.")
        fig = figure(f"Rata-rata {var}", 360)
        fig.add_trace(go.Scatter(x=daily.timestamp, y=daily[var], mode="lines", name=var,
                                 line=dict(color=COLORS[0], width=2.1), connectgaps=False))
        if cmp_var != "(Tanpa pembanding)" and cmp_var in daily.columns:
            p = theme_palette()
            fig.add_trace(go.Scatter(
                x=daily.timestamp, y=daily[cmp_var], mode="lines", name=cmp_var,
                yaxis="y2", line=dict(color=COLORS[2], width=1.8, dash="dot"), connectgaps=False,
            ))
            fig.update_layout(yaxis2=dict(
                title=cmp_var, overlaying="y", side="right", showgrid=False,
                tickfont=dict(color=p["muted"]), title_font=dict(color=p["muted"]),
            ))
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
        show(fig, key="eda_daily_chart")

    with right, st.container(border=True):
        prof_mode = st.radio("Mode profil", ["Distribusi pengukuran", "Pola rata-rata bulanan"], horizontal=True, label_visibility="collapsed")
        if prof_mode == "Distribusi pengukuran":
            st.subheader("Distribusi pengukuran")
            fig = figure("Jumlah observasi", 322)
            if item["hist"]:
                edges = np.asarray(item.edges)
                fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=item["hist"], width=np.diff(edges) * .94,
                                     marker_color=COLORS[0], name=var))
            fig.update_xaxes(title=var)
            show(fig, key="eda_hist_chart")
        else:
            st.subheader("Pola musiman bulanan")
            m_df = daily.set_index("timestamp")[[var]].resample("ME").mean().dropna()
            fig = figure(f"Rata-rata bulanan {var}", 322)
            fig.add_trace(go.Bar(x=m_df.index.strftime("%b %Y"), y=m_df[var], marker_color=COLORS[1], name=var))
            show(fig, key="eda_monthly_chart")

    quality, corr_tab, excluded, split, custom = st.tabs([
        "Kelengkapan data", "Korelasi 12 fitur", "Data & fitur tidak digunakan", "Pembagian waktu", "Eksplorasi CSV"
    ])
    with quality:
        missing = (summary.missing / stats["rows"] * 100).sort_values()
        fig = figure("", 420)
        bar_clrs = ["#ef4444" if idx not in FEATURES else COLORS[1] for idx in missing.index]
        fig.add_trace(go.Bar(x=missing, y=missing.index, orientation="h", marker_color=bar_clrs,
                             text=[f"{v:.1f}%" for v in missing], textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Data hilang (%)", range=[0, 115])
        show(fig, key="eda_missing_chart")
        cols_q = [c for c in ["peran", "observed", "missing", "min", "median", "max"] if c in summary.columns]
        quality_table = summary[cols_q].copy()
        quality_table["hilang (%)"] = (summary.missing / stats["rows"] * 100).round(2)
        st.dataframe(quality_table, width="stretch")
        st.download_button("Unduh statistik data", quality_table.to_csv(), "kualitas_data.csv", "text/csv")

    with corr_tab:
        if "corr_matrix" in stats and "corr_labels" in stats:
            st.subheader("Matriks korelasi Pearson (12 kandidat fitur)")
            st.caption("Kolinearitas tinggi antar kanal MOS dan Ground Truth menjelaskan mengapa GA dapat memangkas fitur redundan.")
            p = theme_palette()
            fig = go.Figure(data=go.Heatmap(
                z=stats["corr_matrix"], x=stats["corr_labels"], y=stats["corr_labels"],
                colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
                text=[[f"{v:.2f}" for v in row] for row in stats["corr_matrix"]],
                texttemplate="%{text}", textfont=dict(size=10),
            ))
            fig.update_layout(
                height=500, margin=dict(l=20, r=20, t=20, b=20),
                template=p["plotly_template"], paper_bgcolor=p["surface"], plot_bgcolor=p["surface"],
                font=dict(color=p["text"]),
            )
            show(fig, key="eda_corr_heatmap")
        else:
            st.info("Matriks korelasi belum tersedia pada artefak ini.")

    with excluded:
        st.subheader("Kolom yang dikeluarkan sebelum pemodelan")
        st.dataframe(pd.DataFrame(stats["excluded_columns"]), hide_index=True, width="stretch")
        st.subheader("Aturan penyaringan baris & data yang tidak dipakai")
        for rule in stats["excluded_data_rules"]:
            if isinstance(rule, dict):
                st.markdown(
                    f'<div class="info-card"><b>{rule.get("aturan", "")}</b>'
                    f'<small>{rule.get("perlakuan", "")}</small></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f"- {rule}")
        st.subheader("12 kandidat fitur yang dimasukkan (Sensor + Ground Truth historis)")
        cand_rows = [{
            "Fitur": f,
            "Kelompok": "Ground Truth historis (t−L…t−1)" if f in GT_FEATURES else "Sensor MOS / Cuaca",
            "Keterangan": FEATURE_ROLES.get(f, ""),
        } for f in FEATURES]
        st.dataframe(pd.DataFrame(cand_rows), hide_index=True, width="stretch")

    with split:
        t_split = st.radio("Target pembagian", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True)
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
                aligned = df[[column]].asfreq("h")
                fig_u = figure(column, 320)
                fig_u.add_trace(go.Scatter(x=aligned.index, y=aligned[column], mode="lines", name=column, connectgaps=False))
                show(fig_u, key="eda_custom_line")
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

# ==============================================================================
# PAGE 2: SELEKSI FITUR GA
# ==============================================================================
elif page == PAGES[2]:
    heading(
        "Seleksi fitur dengan GA",
        "Algoritma genetika menyeleksi subset optimal dari 12 kandidat fitur (8 sensor/cuaca + 4 GT historis).",
    )
    guide_panel("Penjelasan Algoritma Genetika (GA) & fitur yang tidak digunakan", [
        "**Tujuan GA:** Mencari kombinasi fitur paling informatif dari 12 kanal kandidat dengan kromosom biner 12-bit (`1` = dipakai, `0` = tidak dipakai).",
        "**Fungsi fitness:** `RMSE validasi + penalti × (k / 12)` (semakin kecil semakin baik). Penalti ini mencegah model menyimpan fitur yang kontribusinya tipis atau redundan.",
        "**Arti fitur tidak digunakan:** Fitur di tabel kanan bukan berarti tidak berguna secara fisik, melainkan **kolinear/redundan** dengan fitur terpilih lain sehingga penambahannya tidak menurunkan RMSE validasi melampaui penalti kompleksitas.",
        "**Pembanding adil:** Seluruh 12 fitur tetap digunakan pada model pembanding **RNN dasar** dan **PSO + RNN**.",
    ], expanded=False)

    t_name = st.radio("Target seleksi fitur", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True)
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
        show(history_chart(tres["ga"], "Generasi", f"Fitness ({unit})"), key="ga_conv_chart")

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

    ex1, ex2 = st.columns([1.15, 1.35])
    with ex1, st.container(border=True):
        st.subheader("Perbandingan fitur terpilih: CO(GT) vs NOx(GT)")
        co_sel = set(co_res["models"]["hybrid"]["features"])
        nox_sel = set(nox_res["models"]["hybrid"]["features"])
        st.dataframe([
            {
                "Fitur": f,
                "Kelompok": "GT historis" if f in GT_FEATURES else "Sensor / Cuaca",
                "CO(GT)": "✅ Dipakai" if f in co_sel else "— Tidak dipakai",
                "NOx(GT)": "✅ Dipakai" if f in nox_sel else "— Tidak dipakai",
            }
            for f in FEATURES
        ], hide_index=True, width="stretch")
    with ex2, st.container(border=True):
        st.subheader("Inspeksi interaktif kromosom GA per generasi")
        ga_seed = st.selectbox("Pilih seed GA", [g["seed"] for g in tres["ga"]], index=0, key="ga_seed_inspector")
        g_log = next(g for g in tres["ga"] if g["seed"] == ga_seed)
        cdf = pd.DataFrame(g_log["candidates"])
        gen_no = st.slider("Generasi", 1, int(cdf["generation"].max()), int(cdf["generation"].max()), key="ga_gen_inspector")
        sub_c = cdf[cdf["generation"] == gen_no].copy()
        sub_c["Fitur aktif"] = sub_c["bits"].apply(lambda b_str: ", ".join(FEATURES[i] for i, ch in enumerate(b_str) if ch == "1"))
        st.dataframe(
            sub_c[["generation", "bits", "val_rmse", "fitness", "Fitur aktif"]].rename(
                columns={"generation": "Gen", "bits": "Bit 12-Kanal", "val_rmse": f"RMSE Val ({unit})", "fitness": "Fitness"}
            ).round(4),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        f"Konfigurasi GA: populasi {ga_cfg['population']}, {ga_cfg['generations']} generasi, "
        f"turnamen k={ga_cfg['tournament_k']}, crossover {ga_cfg['crossover_rate']}, "
        f"mutasi per bit {ga_cfg['mutation_rate']}, elitisme {ga_cfg['elitism']}. "
        "Fitur yang tidak dipilih GA tetap dipakai pada model pembanding RNN dasar dan PSO + RNN (12 fitur)."
    )

# ==============================================================================
# PAGE 3: OPTIMASI PSO (6 HYPERPARAMETERS ALIGNED WITH UPSTREAM)
# ==============================================================================
elif page == PAGES[3]:
    heading(
        "Optimasi hiperparameter dengan PSO",
        "Kawanan partikel mengeksplorasi 6 hiperparameter RNN: panjang riwayat, unit, learning rate, dropout, batch size, dan L2.",
    )
    guide_panel("Penjelasan 6 hiperparameter RNN & parameter internal PSO", [
        "**6 hiperparameter yang dioptimasi:** `length` (panjang jendela riwayat 4/6/8 jam), `units` (jumlah neuron tersembunyi `tanh`), `lr` (laju belajar Adam), `dropout` (regularisasi acak), `batch_size` (ukuran mini-batch), dan `l2` (penalti bobot untuk mencegah overfitting).",
        "**Parameter internal PSO:** Bobot inersia (`w = 0,65`) menjaga momentum partikel, `c1 = 1,40` menarik partikel ke posisi terbaik pribadinya (*pbest*), `c2 = 1,40` menarik ke solusi terbaik kawanan (*gbest*), dan `v_max = 0,35` membatasi lonjakan kecepatan.",
        "**Anti-leakage evaluasi:** Seluruh fitness PSO dihitung murni pada himpunan **Validasi**, bukan pada himpunan Uji.",
    ], expanded=False)

    c1, c2 = st.columns(2)
    t_name = c1.radio("Target", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True, key="pso_target")
    choice = c2.radio("Ruang fitur", ["Hasil GA", "Seluruh 12 kanal"], horizontal=True, key="pso_space")
    tres = info["targets"][t_name]
    unit = tres["unit"]
    logs = tres["pso_ga" if choice == "Hasil GA" else "pso_full"]
    pso_cfg = info["pso_config"]

    with st.container(border=True):
        st.subheader(f"Konvergensi pencarian PSO ({t_name} · {choice})")
        show(history_chart(logs, "Iterasi", f"RMSE validasi terbaik ({unit})"), key="pso_conv_chart")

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

    with st.expander(f"Perbandingan 6 hiperparameter terpilih antar model & lintasan partikel ({t_name})", expanded=True):
        base_p = tres["models"]["baseline"]["params"]
        pso_p = tres["models"]["pso"]["params"]
        hyb_p = tres["models"]["hybrid"]["params"]
        st.markdown("**Perbandingan Konfigurasi 6 Hiperparameter: Default vs PSO + RNN vs GA + PSO + RNN**")
        st.dataframe(pd.DataFrame([
            {"Hiperparameter": hk, "RNN dasar / GA+RNN (Default)": base_p[hk], "PSO + RNN (12 Fitur)": pso_p[hk], "GA + PSO + RNN (Hibrida)": hyb_p[hk]}
            for hk in ["length", "units", "lr", "dropout", "batch_size", "l2"]
        ]), hide_index=True, width="stretch")

        p_seed = st.selectbox("Inspeksi pergerakan 6 partikel PSO pada seed", [g["seed"] for g in logs], index=0, key="pso_trace_seed")
        p_rec = next(g for g in logs if g["seed"] == p_seed)
        pdf = pd.DataFrame([
            {
                "Iterasi": c["iteration"],
                "Partikel": f"Partikel {c['particle']}",
                "val_rmse": c["val_rmse"],
                **c["params"],
            }
            for c in p_rec["candidates"]
        ])
        fig_pt = figure(f"RMSE Validasi ({unit})", 310)
        for pid, grp in pdf.groupby("Partikel"):
            fig_pt.add_trace(go.Scatter(
                x=grp["Iterasi"],
                y=grp["val_rmse"],
                mode="lines+markers",
                name=pid,
                customdata=np.stack([grp["length"], grp["units"], grp["lr"], grp["dropout"], grp["batch_size"], grp["l2"]], axis=-1),
                hovertemplate=(
                    f"<b>{pid}</b> · Iterasi %{{x}}<br>RMSE Val: %{{y:.4f}} {unit}<br>"
                    "length=%{customdata[0]}j · units=%{customdata[1]} · batch=%{customdata[4]}<br>"
                    "lr=%{customdata[2]} · dropout=%{customdata[3]} · l2=%{customdata[5]}<extra></extra>"
                ),
            ))
        fig_pt.update_xaxes(title="Iterasi PSO", dtick=1)
        show(fig_pt, key="pso_particle_explorer")

    st.caption("Fitness PSO dievaluasi murni pada data validasi (bukan data uji) untuk mencegah kebocoran evaluasi.")

# ==============================================================================
# PAGE 4: JARINGAN SARAF (RESIDUAL ELMAN RNN)
# ==============================================================================
elif page == PAGES[4]:
    heading(
        "Di dalam jaringan saraf (Residual Elman RNN)",
        "Residual Elman RNN memadukan memori rekuren tanh dengan skip-connection linear t−1 dan Cosine LR decay.",
    )
    guide_panel("Penjelasan arsitektur Residual Elman RNN & cara membaca kurva belajar", [
        "**Residual Elman RNN:** Memadukan lapisan rekuren `tanh` (mempelajari pola urutan jam `t−L…t−1`) dengan *linear skip-connection* langsung dari pembacaan terakhir `t−1` agar prediksi tetap stabil terhadap pergeseran level musiman.",
        "**Cosine Annealing LR & L2:** Laju belajar diturunkan halus mengikuti kurva kosinus hingga 10% dari nilai awal, dipadukan regularisasi bobot `L2` untuk konvergensi yang stabil.",
        "**Kurva pembelajaran:** Garis vertikal putus-putus menandai **epoch checkpoint terbaik** berdasarkan MSE validasi terendah (*early stopping* mencegah *overfitting*).",
    ], expanded=False)

    c1, c2, c3 = st.columns([1.2, 1.2, 1.1])
    t_name = c1.radio("Target", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True, key="nn_target")
    key = c2.selectbox("Model", FOUR_MODELS, format_func=MODELS.get, index=3)
    compare_val_curves = c3.checkbox("Bandingkan kurva validasi 4 model", value=False, key="nn_compare_4")

    tres = info["targets"][t_name]
    unit = tres["unit"]
    model = tres["models"][key]
    p = model["params"]
    st.caption(
        f"{p['length']} jam × {len(model['features'])} kanal → {p['units']} unit tanh + skip linear → {t_name} t+1. "
        f"lr={p['lr']} (Cosine decay) · dropout={p['dropout']} · batch_size={p['batch_size']} · l2={p['l2']} · "
        f"checkpoint epoch {model['best_epoch']}."
    )
    mcols = st.columns(4)
    mcols[0].metric(f"MAE uji ({unit})", number(model["test"]["mae"]))
    mcols[1].metric(f"RMSE uji ({unit})", number(model["test"]["rmse"]))
    mcols[2].metric("R² uji", number(model["test"]["r2"]))
    mcols[3].metric("Epoch terbaik", f"Epoch {model['best_epoch']}")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Kurva pembelajaran")
        fig = figure("MSE pada target baku")
        if compare_val_curves:
            for mk in FOUR_MODELS:
                mh = pd.DataFrame(tres["models"][mk]["history"])
                fig.add_trace(go.Scatter(x=mh.epoch, y=mh["val_mse_z"], name=f"Val · {MODELS[mk]}",
                                         line=dict(color=MODEL_COLORS[mk], width=2.1)))
        else:
            h = pd.DataFrame(model["history"])
            for col_n, lbl, clr in [("train_mse_z", "Latih", COLORS[0]), ("val_mse_z", "Validasi", COLORS[2])]:
                fig.add_trace(go.Scatter(x=h.epoch, y=h[col_n], name=lbl, line=dict(color=clr, width=2.1)))
            fig.add_vline(x=model["best_epoch"], line_dash="dot", line_color="#718192")
        fig.update_xaxes(title="Epoch")
        show(fig, key="nn_loss_chart")
    with right, st.container(border=True):
        st.subheader(f"Aktual & prakiraan {t_name} · 7 hari awal")
        preview_chart(predictions_map[t_name], key, t_name, 168, chart_key=f"nn_{t_name}_{key}")

    tkey_short = TKEY_MAP[t_name]
    ckpt_path = directory / f"{tkey_short}_{key}.npz"
    if ckpt_path.exists():
        with st.expander("Inspeksi bobot kanal input rekuren (|Wx|) & skip-connection linear (|Ws|)"):
            with np.load(ckpt_path, allow_pickle=False) as w_npz:
                wx_imp = np.abs(w_npz["wx"]).mean(axis=1)
                ws_imp = np.abs(w_npz["ws"]) if "ws" in w_npz else np.zeros_like(wx_imp)
            wdf = pd.DataFrame({"Fitur": model["features"], "Rekuren |Wx|": wx_imp, "Residual Skip |Ws|": ws_imp}).sort_values("Rekuren |Wx|")
            fig_w = figure("", 320)
            fig_w.add_trace(go.Bar(x=wdf["Rekuren |Wx|"], y=wdf["Fitur"], orientation="h", name="Rekuren |Wx|", marker_color=COLORS[0]))
            fig_w.add_trace(go.Bar(x=wdf["Residual Skip |Ws|"], y=wdf["Fitur"], orientation="h", name="Skip t−1 |Ws|", marker_color=COLORS[2]))
            fig_w.update_layout(barmode="group")
            fig_w.update_xaxes(title="Magnitudo bobot terpelajari")
            show(fig_w, key="nn_weights_bar")

# ==============================================================================
# PAGE 5: ATURAN FUZZY MAMDANI (CO + NOx)
# ==============================================================================
elif page == PAGES[5]:
    heading(
        "Aturan fuzzy Mamdani (CO + NOx)",
        "Dua puluh lima aturan Mamdani (5×5) menggabungkan prakiraan CO(GT) dan NOx(GT) menjadi prioritas verifikasi sensor.",
    )
    st.caption("Skor 0–100 memakai skala internal proyek untuk prioritas verifikasi sensor, bukan AQI/ISPU.")
    guide_panel("Penjelasan Sistem Fuzzy Mamdani 2-Input (CO + NOx)", [
        "**4 tahap Mamdani:** (1) *Fuzzifikasi* nilai `CO(GT)` dan `NOx(GT)` ke 5 himpunan segitiga (*Rendah* s.d. *Sangat tinggi*), (2) *Inferensi* 25 aturan (5×5) memakai operator `AND = min`, (3) *Agregasi* memakai `max`, dan (4) *Defuzzifikasi* metode **Centroid** pada 201 titik grid (0–100).",
        "**Cara membaca Permukaan Keputusan 2D / 3D:** Warna makin merah menandakan skor prioritas makin tinggi. Tanda bintang menunjukkan posisi kombinasi `(CO, NOx)` dari slider saat ini.",
        "**Aturan konservatif:** Jika salah satu polutan tinggi atau keduanya meningkat bersamaan, prioritas verifikasi dinaikkan untuk mencegah lonjakan polusi terlewat.",
        "**Batasan:** Skor 0–100 adalah indikator prioritas verifikasi sensor internal proyek, bukan standar resmi ISPU/AQI.",
    ], expanded=False)

    if "fz_co" not in st.session_state:
        st.session_state["fz_co"] = 3.0
    if "fz_nox" not in st.session_state:
        st.session_state["fz_nox"] = 200.0

    st.caption("Skenario cepat interaktif:")
    pr1, pr2, pr3, pr4 = st.columns(4)
    if pr1.button("🌿 Kondisi Dasar", width="stretch"):
        st.session_state.update(fz_co=0.8, fz_nox=70.0)
        st.rerun()
    if pr2.button("🚗 Jam Sibuk Lalu Lintas", width="stretch"):
        st.session_state.update(fz_co=3.5, fz_nox=320.0)
        st.rerun()
    if pr3.button("🏭 Lonjakan NOx Tinggi", width="stretch"):
        st.session_state.update(fz_co=2.0, fz_nox=650.0)
        st.rerun()
    if pr4.button("🚨 Puncak Polusi Ganda", width="stretch"):
        st.session_state.update(fz_co=9.2, fz_nox=820.0)
        st.rerun()

    s1, s2 = st.columns(2)
    co_val = s1.slider("CO(GT) untuk memeriksa aturan (mg/m³)", 0.0, 12.0, key="fz_co", step=0.1)
    nox_val = s2.slider("NOx(GT) untuk memeriksa aturan (ppb)", 0.0, 1000.0, key="fz_nox", step=10.0)
    score, idx, deg_co, deg_nox, rule_act, _out_strength, agg = fuzzy_detail(co_val, nox_val)

    a, b = st.columns(2)
    a.metric("Skor pemantauan", f"{score:.2f} / 100")
    b.metric("Prioritas verifikasi", f"{ICONS[idx]} {LEVELS[idx]}")
    st.info(f"**Tindak lanjut ({LEVELS[idx]}):** {ACTIONS[idx]}")

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.subheader("Keanggotaan CO(GT)")
        x_co = np.linspace(0, 12, 181)
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(memberships(x_co, CO_CENTERS).T):
            fig.add_trace(go.Scatter(x=x_co, y=vals, name=LEVELS[i]))
        fig.add_vline(x=co_val, line_dash="dot")
        fig.update_xaxes(title="CO (mg/m³)")
        show(fig, key="fuzzy_co_mf")
    with c2, st.container(border=True):
        st.subheader("Keanggotaan NOx(GT)")
        x_nox = np.linspace(0, 1000, 201)
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(memberships(x_nox, NOX_CENTERS).T):
            fig.add_trace(go.Scatter(x=x_nox, y=vals, name=LEVELS[i]))
        fig.add_vline(x=nox_val, line_dash="dot")
        fig.update_xaxes(title="NOx (ppb)")
        show(fig, key="fuzzy_nox_mf")
    with c3, st.container(border=True):
        st.subheader("Agregasi & centroid")
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(memberships(GRID, OUT_CENTERS).T):
            fig.add_trace(go.Scatter(x=GRID, y=vals, name=LEVELS[i], opacity=0.38))
        fig.add_trace(go.Scatter(x=GRID, y=agg, name="Agregasi", fill="tozeroy", line=dict(color=COLORS[0], width=2.3)))
        fig.add_vline(x=score, line_dash="dot")
        fig.update_xaxes(title="Skor prioritas (0–100)")
        show(fig, key="fuzzy_agg")

    surf_col, mat_col = st.columns([1.18, 1.32])
    with surf_col, st.container(border=True):
        surf_view = st.radio("Permukaan keputusan (CO × NOx)", ["Heatmap 2D", "Permukaan 3D Interaktif"], horizontal=True)
        co_g, nox_g, z_surf = fuzzy_surface_grid()
        pal = theme_palette()
        if surf_view == "Heatmap 2D":
            fig_s = go.Figure(data=go.Heatmap(
                x=co_g, y=nox_g, z=z_surf, colorscale="YlOrRd", zmin=0, zmax=100,
                colorbar=dict(title="Skor"),
            ))
            fig_s.add_trace(go.Scatter(
                x=[co_val], y=[nox_val], mode="markers", name="Posisi slider",
                marker=dict(color="#0f172a", size=13, symbol="star", line=dict(color="white", width=1.6)),
            ))
            fig_s.update_layout(
                height=345, margin=dict(l=16, r=16, t=20, b=20),
                template=pal["plotly_template"], paper_bgcolor=pal["surface"], plot_bgcolor=pal["surface"],
                font=dict(color=pal["text"]), xaxis_title="CO(GT) (mg/m³)", yaxis_title="NOx(GT) (ppb)",
            )
            show(fig_s, key="fuzzy_surface_2d")
        else:
            fig_3d = go.Figure(data=[
                go.Surface(x=co_g, y=nox_g, z=z_surf, colorscale="YlOrRd", cmin=0, cmax=100, opacity=0.92),
                go.Scatter3d(x=[co_val], y=[nox_val], z=[score + 1.5], mode="markers",
                             marker=dict(size=7, color="#14b897"), name="Posisi slider"),
            ])
            fig_3d.update_layout(
                height=345, margin=dict(l=0, r=0, t=12, b=10),
                template=pal["plotly_template"], paper_bgcolor=pal["surface"], font=dict(color=pal["text"]),
                scene=dict(xaxis_title="CO (mg/m³)", yaxis_title="NOx (ppb)", zaxis_title="Skor"),
            )
            show(fig_3d, key="fuzzy_surface_3d")

    with mat_col, st.container(border=True):
        st.subheader("Matriks 25 aturan Mamdani (CO × NOx)")
        matrix_df = pd.DataFrame(
            [[f"{LEVELS[RULE_MATRIX[i][j]]} ({rule_act[i, j]:.2f})" for j in range(5)] for i in range(5)],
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

# ==============================================================================
# PAGE 6: PREDIKSI DAN SIMULASI
# ==============================================================================
elif page == PAGES[6]:
    heading(
        "Coba prakiraan CO & NOx satu jam ke depan",
        "Pilih model, ubah nilai sensor atau unggah CSV, lalu lihat prakiraan CO(GT), NOx(GT), interval kepercayaan 90%, dan prioritas Fuzzy.",
    )
    guide_panel("Panduan simulasi prakiraan & arti Interval Kepercayaan 90%", [
        "**Pemilih 4 model & tabel pembanding:** Anda dapat memilih model inferensi aktif sekaligus melihat perbandingan langsung keempat model (**RNN dasar**, **GA + RNN**, **PSO + RNN**, **GA + PSO + RNN**) pada jam target yang sama.",
        "**Interval Kepercayaan 90% (PI 90%):** Batang galat / pita bayangan menunjukkan rentang ketidakpastian `±1,645 × RMSE validasi` (dibatasi `≥ 0`), membantu menilai batas atas potensi lonjakan polutan.",
        "**Simulasi What-If Sensor:** Geser persentase perubahan sensor/polutan pada tab *Simulasi What-If* untuk menguji respons keempat model secara *real-time*.",
    ], expanded=False)

    model_choice = st.radio(
        "Model inferensi aktif",
        FOUR_MODELS,
        format_func=MODELS.get,
        index=3,
        horizontal=True,
        key="infer_model_key",
    )
    req_len = max(
        co_res["models"][model_choice]["params"]["length"],
        nox_res["models"][model_choice]["params"]["length"],
    )
    st.caption(
        f"Model aktif: **{MODELS[model_choice]}** · Minimal {req_len} jam berurutan · "
        "−200 atau sel kosong untuk nilai hilang · Interval kepercayaan 90% dihitung dari RMSE validasi."
    )

    sample = pd.read_csv(directory / "contoh_sensor.csv")
    manual, whatif, batch, training = st.tabs([
        "Input manual",
        "Simulasi What-If Sensor",
        "Unggah CSV",
        "Pelatihan ulang",
    ])

    with manual:
        st.caption("Contoh di bawah berasal dari periode uji eksperimen aktif (12 kanal lengkap). Edit nilai lalu klik **Hitung prakiraan**.")
        edited = st.data_editor(
            sample,
            hide_index=True,
            width="stretch",
            key=f"manual_{directory.name}_{info['source_sha256'][:10]}",
        )
        signature = sha256((str(directory) + model_choice + edited.to_csv(index=False)).encode()).hexdigest()
        if st.button("Hitung prakiraan", type="primary", key="predict_manual"):
            st.session_state.pop("manual_result", None)
            try:
                out_df = forecast(edited, directory, model_key=model_choice)
                cmp_4 = forecast_four_models(edited, directory, model_labels=MODELS)
                st.session_state["manual_result"] = (signature, out_df.iloc[-1], cmp_4)
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

        saved = st.session_state.get("manual_result")
        if saved and saved[0] == signature:
            _, row, cmp_4 = saved
            if pd.isna(row.CO_mg_m3) or pd.isna(row.NOx_ppb):
                st.warning(row.tindak_lanjut)
            else:
                a, b, c = st.columns(3)
                a.metric("Prakiraan CO(GT)", f"{row.CO_mg_m3:.3f} mg/m³",
                         f"PI 90%: {row.CO_low:.2f} – {row.CO_high:.2f}", delta_color="off")
                b.metric("Prakiraan NOx(GT)", f"{row.NOx_ppb:.1f} ppb",
                         f"PI 90%: {row.NOx_low:.0f} – {row.NOx_high:.0f}", delta_color="off")
                c.metric("Skor Fuzzy (CO + NOx)", f"{row.skor:.2f} / 100", row.prioritas, delta_color="off")
                st.success(f"{row.timestamp_target} · {MODELS[model_choice]} · {row.prioritas}. {row.tindak_lanjut}")

                hist_df = edited.copy()
                hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
                pal = theme_palette()
                g1, g2 = st.columns(2)
                with g1, st.container(border=True):
                    st.subheader("Grafik CO(GT) setelah forecasting")
                    fig_co = figure("CO(GT) (mg/m³)", 315)
                    if "CO(GT)" in hist_df.columns:
                        fig_co.add_trace(go.Scatter(
                            x=hist_df["timestamp"], y=hist_df["CO(GT)"].replace(-200, np.nan),
                            mode="lines+markers", name="Riwayat CO(GT)", line=dict(color=pal["actual"], width=2.2),
                        ))
                    if not cmp_4.empty:
                        for _, mr in cmp_4.iterrows():
                            mk = mr["key"]
                            if mk != model_choice:
                                fig_co.add_trace(go.Scatter(
                                    x=[row.timestamp_target], y=[mr["CO(GT) (mg/m³)"]], mode="markers",
                                    name=mr["Model"], marker=dict(color=MODEL_COLORS[mk], size=9, opacity=0.75),
                                ))
                    fig_co.add_trace(go.Scatter(
                        x=[row.timestamp_target], y=[row.CO_mg_m3], mode="markers",
                        name=f"{MODELS[model_choice]} ± PI 90%",
                        error_y=dict(type="data", symmetric=False,
                                     array=[row.CO_high - row.CO_mg_m3],
                                     arrayminus=[row.CO_mg_m3 - row.CO_low], color=MODEL_COLORS[model_choice]),
                        marker=dict(color=MODEL_COLORS[model_choice], size=13, symbol="star"),
                    ))
                    fig_co.update_xaxes(title="Waktu")
                    show(fig_co, key="manual_co_chart")

                with g2, st.container(border=True):
                    st.subheader("Grafik NOx(GT) setelah forecasting")
                    fig_nox = figure("NOx(GT) (ppb)", 315)
                    if "NOx(GT)" in hist_df.columns:
                        fig_nox.add_trace(go.Scatter(
                            x=hist_df["timestamp"], y=hist_df["NOx(GT)"].replace(-200, np.nan),
                            mode="lines+markers", name="Riwayat NOx(GT)", line=dict(color=pal["actual"], width=2.2),
                        ))
                    if not cmp_4.empty:
                        for _, mr in cmp_4.iterrows():
                            mk = mr["key"]
                            if mk != model_choice:
                                fig_nox.add_trace(go.Scatter(
                                    x=[row.timestamp_target], y=[mr["NOx(GT) (ppb)"]], mode="markers",
                                    name=mr["Model"], marker=dict(color=MODEL_COLORS[mk], size=9, opacity=0.75),
                                ))
                    fig_nox.add_trace(go.Scatter(
                        x=[row.timestamp_target], y=[row.NOx_ppb], mode="markers",
                        name=f"{MODELS[model_choice]} ± PI 90%",
                        error_y=dict(type="data", symmetric=False,
                                     array=[row.NOx_high - row.NOx_ppb],
                                     arrayminus=[row.NOx_ppb - row.NOx_low], color=MODEL_COLORS[model_choice]),
                        marker=dict(color=MODEL_COLORS[model_choice], size=13, symbol="star"),
                    ))
                    fig_nox.update_xaxes(title="Waktu")
                    show(fig_nox, key="manual_nox_chart")

                if not cmp_4.empty:
                    st.subheader("Perbandingan hasil prakiraan 4 model pada jam target")
                    st.dataframe(
                        cmp_4.drop(columns=["key", "timestamp_target"]).round({"CO(GT) (mg/m³)": 4, "NOx(GT) (ppb)": 2, "Skor Fuzzy (/100)": 2}),
                        hide_index=True,
                        width="stretch",
                    )
        elif saved:
            st.info("Masukan berubah (atau model diganti). Klik Hitung prakiraan untuk memperbarui hasil.")

    with whatif:
        st.caption("Geser slider di bawah untuk mensimulasikan perubahan sensor/polutan pada 3 jam terakhir dan amati respons 4 model secara real-time.")
        w1, w2, w3, w4 = st.columns(4)
        co_shift = w1.slider("Perubahan CO & C6H6 (%)", -50, 150, 0, 5, key="wi_co_pct")
        nox_shift = w2.slider("Perubahan NOx & NO2 (%)", -50, 150, 0, 5, key="wi_nox_pct")
        mos_shift = w3.slider("Perubahan sensor PT08 (%)", -30, 80, 0, 5, key="wi_mos_pct")
        t_shift = w4.slider("Perubahan suhu T (°C)", -10.0, 10.0, 0.0, 0.5, key="wi_temp_deg")

        sim_in = sample.copy()
        tail = sim_in.index[-3:]
        for cc in ["CO(GT)", "C6H6(GT)"]:
            if cc in sim_in.columns:
                sim_in.loc[tail, cc] = np.maximum(0.05, sim_in.loc[tail, cc] * (1.0 + co_shift / 100.0))
        for cn in ["NOx(GT)", "NO2(GT)"]:
            if cn in sim_in.columns:
                sim_in.loc[tail, cn] = np.maximum(1.0, sim_in.loc[tail, cn] * (1.0 + nox_shift / 100.0))
        for cp in [c for c in sim_in.columns if c.startswith("PT08.")]:
            sim_in.loc[tail, cp] = np.maximum(50.0, sim_in.loc[tail, cp] * (1.0 + mos_shift / 100.0))
        if "T" in sim_in.columns:
            sim_in.loc[tail, "T"] = sim_in.loc[tail, "T"] + t_shift

        base_r = forecast(sample, directory, model_key=model_choice).iloc[-1]
        sim_r = forecast(sim_in, directory, model_key=model_choice).iloc[-1]
        sim_4 = forecast_four_models(sim_in, directory, model_labels=MODELS)

        st.markdown(
            f'<div class="param-grid">'
            f'<div class="param-box"><div class="k">CO(GT) · {MODELS[model_choice]}</div><div class="v">{sim_r.CO_mg_m3:.3f} mg/m³ ({sim_r.CO_mg_m3 - base_r.CO_mg_m3:+.3f})</div></div>'
            f'<div class="param-box"><div class="k">NOx(GT) · {MODELS[model_choice]}</div><div class="v">{sim_r.NOx_ppb:.1f} ppb ({sim_r.NOx_ppb - base_r.NOx_ppb:+.1f})</div></div>'
            f'<div class="param-box"><div class="k">Skor Fuzzy 2-Input</div><div class="v">{sim_r.skor:.2f} / 100</div></div>'
            f'<div class="param-box"><div class="k">Prioritas Pemantauan</div><div class="v">{sim_r.prioritas}</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if not sim_4.empty:
            st.dataframe(
                sim_4.drop(columns=["key", "timestamp_target"]).round({"CO(GT) (mg/m³)": 4, "NOx(GT) (ppb)": 2, "Skor Fuzzy (/100)": 2}),
                hide_index=True,
                width="stretch",
            )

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
                if len(out) > 1:
                    g1, g2 = st.columns(2)
                    with g1:
                        st.subheader("Grafik prakiraan CO(GT) + PI 90%")
                        fig_bco = figure("CO(GT) (mg/m³)", 295)
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_high"],
                                                     line=dict(width=0), showlegend=False))
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_low"],
                                                     fill="tonexty", fillcolor="rgba(20,184,151,0.18)",
                                                     line=dict(width=0), name="PI 90%"))
                        fig_bco.add_trace(go.Scatter(x=out["timestamp_target"], y=out["CO_mg_m3"],
                                                     mode="lines+markers", name="CO(GT)", line=dict(color=COLORS[0])))
                        show(fig_bco, key="batch_co_chart")
                    with g2:
                        st.subheader("Grafik prakiraan NOx(GT) + PI 90%")
                        fig_bnox = figure("NOx(GT) (ppb)", 295)
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_high"],
                                                      line=dict(width=0), showlegend=False))
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_low"],
                                                      fill="tonexty", fillcolor="rgba(245,158,11,0.20)",
                                                      line=dict(width=0), name="PI 90%"))
                        fig_bnox.add_trace(go.Scatter(x=out["timestamp_target"], y=out["NOx_ppb"],
                                                      mode="lines+markers", name="NOx(GT)", line=dict(color=COLORS[2])))
                        show(fig_bnox, key="batch_nox_chart")
                st.dataframe(out, hide_index=True, width="stretch")
                st.download_button("Unduh hasil prediksi CO & NOx", out.to_csv(index=False),
                                   "prakiraan_CO_NOx.csv", "text/csv")
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

    with training:
        st.write("Latih kembali keempat model untuk target CO(GT) dan NOx(GT) dengan prosedur 6-hiperparameter PSO yang sama.")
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

# ==============================================================================
# PAGE 7: PERBANDINGAN MODEL
# ==============================================================================
else:
    heading(
        "Perbandingan 4 model (CO & NOx)",
        "Evaluasi adil keempat model (RNN dasar, GA + RNN, PSO + RNN, GA + PSO + RNN) pada target waktu uji yang identik.",
    )
    guide_panel("Penjelasan metrik evaluasi & cara membaca perbandingan 4 model", [
        "**MAE (Mean Absolute Error):** Rata-rata selisih absolut antara prediksi dan aktual (satuan sama dengan target; makin kecil makin baik).",
        "**RMSE (Root Mean Squared Error):** Memberi bobot lebih berat pada kesalahan besar/lonjakan ekstrem (makin kecil makin baik).",
        "**R² (Koefisien Determinasi):** Proporsi variasi data aktual yang berhasil dijelaskan model (mendekati `1,0` makin baik).",
        "**Bias:** Rata-rata `(prediksi − aktual)`. Nilai positif berarti cenderung menaksir lebih tinggi (*over-predict*), negatif berarti lebih rendah (*under-predict*); mendekati `0` paling seimbang.",
        "**Persistensi:** Pembanding naif yang mengasumsikan nilai jam `t` sama dengan jam `t−1` (dapat ditampilkan atau disembunyikan lewat kotak centang).",
    ], expanded=False)

    with st.expander("Ringkasan berdampingan CO(GT) vs NOx(GT)", expanded=False):
        s_co, s_nox = st.columns(2)
        with s_co:
            st.markdown("**CO(GT) · mg/m³**")
            st.dataframe(co_table_all.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        with s_nox:
            st.markdown("**NOx(GT) · ppb**")
            st.dataframe(nox_table_all.drop(columns=["key"]).round(4), hide_index=True, width="stretch")

    c_top1, c_top2, c_top3 = st.columns([1.25, 1.1, 1.25])
    t_name = c_top1.radio("Target evaluasi", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True, key="cmp_target")
    metric = c_top2.radio("Metrik peringkat", ["MAE", "RMSE", "R²"], horizontal=True)
    show_pers = c_top3.checkbox("Sertakan pembanding Persistensi", value=True, key="cmp_show_pers")

    unit = TARGET_UNITS[t_name]
    tres_cmp = co_res if t_name == "CO(GT)" else nox_res
    table = results_table(tres_cmp, t_name, include_persistence=show_pers, include_hyperparams=True)
    predictions = predictions_map[t_name]

    ranked = table.sort_values(metric, ascending=(metric != "R²"))
    left, right = st.columns([1.05, 1.55])
    with left, st.container(border=True):
        st.subheader(f"Peringkat {t_name} berdasarkan {metric}")
        fig = figure("", 320)
        fmt = "{:.4f}" if metric == "R²" else ("{:.3f}" if t_name == "CO(GT)" else "{:.2f}")
        fig.add_trace(go.Bar(
            y=ranked.Model,
            x=ranked[metric],
            orientation="h",
            marker_color=[MODEL_COLORS.get(k, COLORS[0]) for k in ranked["key"]],
            text=[fmt.format(v) for v in ranked[metric]],
            textposition="outside",
            cliponaxis=False,
        ))
        fig.update_yaxes(autorange="reversed")
        unit_lbl = "" if metric == "R²" else f" ({unit})"
        fig.update_xaxes(title=f"{metric}{unit_lbl}", range=[0, float(ranked[metric].max()) * 1.45])
        show(fig, key=f"rank_{t_name}_{metric}")

    with right, st.container(border=True):
        st.subheader(f"Hasil uji & 6 hiperparameter ({t_name})")
        st.dataframe(table.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        st.caption(f"{len(predictions):,} target uji identik. Pemilihan checkpoint dilakukan murni pada data validasi.")

    st.subheader(f"Grafik perbandingan 4 model pada periode uji ({t_name})")
    curve_opts = FOUR_MODELS + (["persistensi"] if show_pers else [])
    selected = st.multiselect("Kurva model", curve_opts, default=FOUR_MODELS,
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
        key = st.selectbox("Model untuk diagnosis scatter", FOUR_MODELS, format_func=MODELS.get, index=3)
        a, b = st.columns(2)
        with a:
            fig = figure(f"Prediksi ({unit})")
            fig.add_trace(go.Scatter(x=predictions.aktual, y=predictions[key], mode="markers", name=MODELS[key],
                                     marker=dict(color=MODEL_COLORS[key], opacity=0.38, size=5)))
            top = float(max(predictions.aktual.max(), predictions[key].max()))
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], name="Ideal", line=dict(color="#7a8fa6", dash="dot")))
            fig.update_xaxes(title=f"Aktual ({unit})")
            show(fig, key=f"diag_sc_{t_name}_{key}")
        with b:
            fig = figure(f"Residu: Prediksi − aktual ({unit})")
            for mk in FOUR_MODELS:
                fig.add_trace(go.Box(y=predictions[mk] - predictions.aktual, name=MODELS[mk],
                                     marker_color=MODEL_COLORS[mk], boxmean=True))
            fig.add_hline(y=0, line_dash="dot", line_color="#7a8fa6")
            show(fig, key=f"diag_box_{t_name}")

    pred_file = "test_predictions_co.csv" if t_name == "CO(GT)" else "test_predictions_nox.csv"
    d1, d2 = st.columns(2)
    d1.download_button(f"Unduh prediksi uji {t_name}", (directory / pred_file).read_bytes(),
                       pred_file, "text/csv", width="stretch")
    d2.download_button(f"Unduh metrik 4 model ({t_name})", table.drop(columns=["key"]).to_csv(index=False),
                       f"metrik_{t_name.split('(')[0].lower()}.csv", "text/csv", width="stretch")

st.markdown(
    '<div class="footnote">TE2514031 · Teknik Elektro ITK · Kelompok 9<br>'
    "Ariyo Arianto · Jhosua George Kamagi · Vandri Afli Navi Almas · Bernadt Jansen Rajagukguk</div>",
    unsafe_allow_html=True,
)
if is_original:
    st.caption("Sumber: [UCI Air Quality · DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)")
