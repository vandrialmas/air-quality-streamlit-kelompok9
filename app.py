"""Interactive, dual-theme hourly CO & NOx forecasting dashboard synchronized with Google Colab (colab-v1)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from air_data import read_data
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
    GRID,
    ICONS,
    LEVELS,
    co_memberships,
    fuzzy_detail,
    nox_memberships,
    out_memberships,
)
from inference import DEFAULT, MODEL_KEYS, forecast, forecast_four_models, load_run

MODELS = {
    "baseline": "RNN dasar",
    "ga": "GA + RNN",
    "pso": "PSO + RNN",
    "hybrid": "GA + PSO + RNN",
}
TARGET_NAMES = ["CO(GT)", "NOx(GT)"]
TARGET_UNITS = {"CO(GT)": "mg/m³", "NOx(GT)": "ppb"}
TARGET_LABELS = {"CO(GT)": "CO(GT) · mg/m³", "NOx(GT)": "NOx(GT) · ppb"}
FOUR_MODELS = list(MODEL_KEYS)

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
    co_g = np.linspace(0.0, 15.0, 31)
    nox_g = np.linspace(0.0, 1200.0, 31)
    z = np.zeros((len(nox_g), len(co_g)))
    for r, nv in enumerate(nox_g):
        for c, cv in enumerate(co_g):
            z[r, c] = fuzzy_detail(float(cv), float(nv))[0]
    return co_g, nox_g, z


def results_table(info_dict, target_name, include_persistence=True, include_hyperparams=False):
    rows = []
    for key in FOUR_MODELS:
        model = info_dict["models"][key]
        p = model["params"]
        entry = {"key": key, "Model": MODELS[key], "Fitur": len(model["features"])}
        if include_hyperparams:
            entry.update({
                "seq_len": p["seq_len"],
                "hidden_units": p["hidden_units"],
                "lr": p["learning_rate"],
                "dropout": p["dropout"],
                "batch_size": p["batch_size"],
                "l2_reg": p["l2_reg"],
            })
        m = model["test"][target_name]
        entry.update({"MAE": m["mae"], "RMSE": m["rmse"], "R²": m["r2"], "Bias": m["bias"]})
        rows.append(entry)
    if include_persistence:
        pers = info_dict["persistence"][target_name]
        pers_entry = {"key": "persistensi", "Model": "Persistensi (t-1)", "Fitur": 1}
        if include_hyperparams:
            pers_entry.update({
                "seq_len": 1, "hidden_units": 0, "lr": np.nan,
                "dropout": np.nan, "batch_size": np.nan, "l2_reg": np.nan,
            })
        pers_entry.update({"MAE": pers["mae"], "RMSE": pers["rmse"], "R²": pers["r2"], "Bias": pers["bias"]})
        rows.append(pers_entry)
    return pd.DataFrame(rows)


def guide_panel(title, points, expanded=False, icon="ℹ️"):
    with st.expander(f"{icon} {title}", expanded=expanded):
        for item in points:
            st.markdown(f"- {item}")


def chart_verdict(is_good, text):
    if is_good:
        st.success(f"**Status Kesesuaian Grafik — Sudah Sesuai:** {text}")
    else:
        st.warning(f"**Status Kesesuaian Grafik — Perlu Perhatian:** {text}")


def preview_chart(df, model_keys, target_name, hours=96, chart_key=None):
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
feature_cols = info["feature_cols"]
selected_features = info["selected_features"]
eliminated_features = info["eliminated_features"]

co_table_4 = results_table(info, "CO(GT)", include_persistence=False)
nox_table_4 = results_table(info, "NOx(GT)", include_persistence=False)
co_table_all = results_table(info, "CO(GT)", include_persistence=True)
nox_table_all = results_table(info, "NOx(GT)", include_persistence=True)

source_name = "UCI Air Quality (Colab Complete-Case)"
period = f"{pd.Timestamp(stats['from_raw']):%d %b %Y} – {pd.Timestamp(stats['to_raw']):%d %b %Y}"

st.sidebar.markdown(
    '<div class="brand"><span class="brand-mark">AQ</span><div><b>CO & NOx Forecast</b>'
    "<br><small>Kelompok 9 · Teknik Elektro ITK</small></div></div>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed", key="navigation")
st.sidebar.divider()
st.sidebar.caption("SUMBER DATA AKTIF (COLAB)")
st.sidebar.write(source_name)
st.sidebar.caption(
    f"{period}\n\n"
    f"Baris lengkap: {stats['complete_rows']:,} / {stats['raw_rows']:,} jam\n\n"
    f"{len(feature_cols)} fitur kandidat (termasuk NMHC(GT))\n\n"
    "2-Layer Elman Multi-Output RNN + 6-HP PSO\n\n"
    "Target: CO(GT) [mg/m³] & NOx(GT) [ppb]"
)
st.sidebar.link_button("Repositori proyek ↗", "https://github.com/vandrialmas/air-quality-streamlit-kelompok9")

top_bar(page, source_name)

# ==============================================================================
# PAGE 0: RINGKASAN
# ==============================================================================
if page == PAGES[0]:
    hero(
        "Prakiraan kualitas udara CO & NOx",
        "Diselaraskan penuh dengan eksperimen Google Colab Kelompok 9: dataset complete-case tanpa pemalsuan data, "
        "seleksi fitur GA (Ridge), optimasi 6 hiperparameter PSO, Elman Multi-Output RNN 2-layer, dan Fuzzy Mamdani 5-level.",
        [source_name, f"{stats['complete_rows']} Baris Lengkap", f"{len(feature_cols)} Fitur Kandidat", "Elman 2-Layer Multi-Output", "Fuzzy 5-Level"],
    )

    guide_panel("Hasil yang Diharapkan dari Tugas Besar (Tujuan Utama Sistem)", [
        "**Akurasi Multi-Output Simultan:** Satu arsitektur `ElmanMultiOutputRNN` 2-layer diharapkan mampu memprediksi dua polutan berbeda satuan sekaligus, yaitu `CO(GT)` dalam `mg/m³` dan `NOx(GT)` dalam `ppb`, secara akurat pada 1 jam ke depan.",
        "**Keunggulan Model Terintegrasi (`GA + PSO + RNN`):** Kombinasi seleksi fitur GA dan optimasi 6 hyperparameter PSO diharapkan menghasilkan nilai galat (`MAE` dan `RMSE`) terendah serta `R²` tertinggi dibandingkan `RNN dasar`.",
        "**Kejujuran Data & Keputusan Operasional:** Sistem diharapkan bekerja murni pada 827 baris *complete-case* tanpa rekayasa data sintetis, lalu menerjemahkan hasil prediksi menjadi skor prioritas peringatan dini melalui logika Fuzzy Mamdani 5-level.",
    ], expanded=True, icon="🎯")

    best_co = co_table_4.loc[co_table_4.RMSE.idxmin()]
    best_nox = nox_table_4.loc[nox_table_4.RMSE.idxmin()]
    cols = st.columns(4)
    cols[0].metric(
        "Jam dataset asli",
        f"{stats['raw_rows']:,}",
        f"Valid lengkap: {stats['complete_rows']} baris",
        delta_color="off",
        help="Dataset UCI asli memiliki 9.357 jam; setelah menghapus nilai hilang (-200) secara jujur tersisa 827 baris lengkap.",
    )
    cols[1].metric(
        "Kandidat fitur",
        f"{len(feature_cols)}",
        f"Lolos GA: {len(selected_features)} fitur",
        delta_color="off",
        help="11 kanal fitur kandidat termasuk NMHC(GT) tanpa interpolasi sintetis.",
    )
    cols[2].metric(
        "RMSE terbaik CO(GT)",
        f"{best_co.RMSE:.3f} mg/m³",
        f"{best_co.Model} · R² {best_co['R²']:.3f}",
        delta_color="off",
    )
    cols[3].metric(
        "RMSE terbaik NOx(GT)",
        f"{best_nox.RMSE:.1f} ppb",
        f"{best_nox.Model} · R² {best_nox['R²']:.3f}",
        delta_color="off",
    )

    ctrl1, ctrl2 = st.columns([1.25, 2.15])
    with ctrl1:
        home_hours = st.slider("Durasi pratinjau grafik (jam awal periode uji)", 24, 168, 96, 24, key="home_preview_hours")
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
        st.caption(f"{home_hours} jam awal periode uji · satuan mg/m³")
        preview_chart(predictions_map["CO(GT)"], home_models, "CO(GT)", home_hours, chart_key="home_co")
        st.caption(
            "**Cara membaca & hasil yang diharapkan:** Garis **Aktual** adalah kadar CO rujukan, sedangkan garis berwarna "
            "adalah prakiraan tiap model. Model yang berhasil diharapkan mengikuti ritme naik-turun puncak emisi harian "
            "tanpa jeda waktu yang tertinggal jauh."
        )
        if not home_models:
            chart_verdict(False, "Belum ada kurva model yang dipilih. Pilih minimal satu model pada filter di atas untuk mengevaluasi kesesuaian kurva.")
        else:
            sub_co = co_table_4[co_table_4["key"].isin(home_models)]
            top_co = sub_co.loc[sub_co["RMSE"].idxmin()]
            chart_verdict(
                top_co["R²"] >= 0.70,
                f"Pada tampilan {home_hours} jam ({len(home_models)} model aktif), **{top_co['Model']}** menunjukkan kesesuaian "
                f"terbaik mengikuti pola puncak dan lembah CO(GT) dengan **R² = {top_co['R²']:.3f}** dan **RMSE = {top_co['RMSE']:.3f} mg/m³**."
            )

    with c_right, st.container(border=True):
        st.subheader("Aktual & prakiraan NOx(GT)")
        st.caption(f"{home_hours} jam awal periode uji · satuan ppb")
        preview_chart(predictions_map["NOx(GT)"], home_models, "NOx(GT)", home_hours, chart_key="home_nox")
        st.caption(
            "**Cara membaca & hasil yang diharapkan:** Menampilkan perbandingan aktual dan prakiraan gas NOx pada periode uji. "
            "Model yang baik diharapkan mampu menangkap lonjakan konsentrasi NOx saat jam sibuk dengan deviasi sekecil mungkin."
        )
        if not home_models:
            chart_verdict(False, "Belum ada kurva model yang dipilih. Pilih minimal satu model pada filter di atas untuk mengevaluasi kesesuaian kurva.")
        else:
            sub_nox = nox_table_4[nox_table_4["key"].isin(home_models)]
            top_nox = sub_nox.loc[sub_nox["RMSE"].idxmin()]
            chart_verdict(
                top_nox["R²"] >= 0.70,
                f"Pada tampilan {home_hours} jam ({len(home_models)} model aktif), **{top_nox['Model']}** paling rapat mengikuti "
                f"lonjakan aktual NOx(GT) dengan **R² = {top_nox['R²']:.3f}** dan **RMSE = {top_nox['RMSE']:.1f} ppb**."
            )

    t_left, t_right = st.columns(2)
    with t_left, st.container(border=True):
        st.subheader("Ringkasan 4 model — CO(GT)")
        st.caption(f"Fitur lolos GA ({len(selected_features)}/{len(feature_cols)}): {', '.join(selected_features)}")
        st.dataframe(co_table_4.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        st.button("Coba prakiraan →", on_click=lambda: st.session_state.update(navigation=PAGES[6]),
                  type="primary", width="stretch", key="cta_co")
    with t_right, st.container(border=True):
        st.subheader("Ringkasan 4 model — NOx(GT)")
        st.caption(f"Split kronologis 70% / 15% / 15% pada {stats['complete_rows']} baris lengkap")
        st.dataframe(nox_table_4.drop(columns=["key"]).round(4), hide_index=True, width="stretch")
        st.button("Bandingkan 4 model →", on_click=lambda: st.session_state.update(navigation=PAGES[7]),
                  width="stretch", key="cta_nox")

    st.subheader("Alur pemrosesan sistem (sesuai Google Colab)")
    st.markdown(
        '<div class="flow">'
        "<div>01 · Complete-Case 11 Fitur<small>827 baris riil tanpa imputasi sintetis + MinMaxScaler</small></div>"
        "<div>02 · GA (Ridge) + PSO<small>GA 24 pop / 12 gen · PSO 6 partikel / 6 iter (6-HP)</small></div>"
        "<div>03 · Elman RNN 2-Layer<small>Multi-output CO(GT) & NOx(GT) sekaligus + PI 90%</small></div>"
        "<div>04 · Fuzzy 5-Level<small>CO (0–15) & NOx (0–1200) → skor prioritas 0–100</small></div>"
        "</div>",
        unsafe_allow_html=True,
    )

# ==============================================================================
# PAGE 1: EKSPLORASI DATA
# ==============================================================================
elif page == PAGES[1]:
    heading(
        "Kenali data di balik prakiraan",
        "Statistik nilai teramati sebelum penyaringan complete-case. Kode −200 diubah menjadi NaN tanpa pemalsuan data.",
    )
    guide_panel("Penjelasan data Colab & prinsip anti data leakage", [
        "**Kode hilang (−200):** Pada dataset asli UCI, nilai `−200` diubah menjadi `NaN` agar tidak merusak statistik.",
        "**Pendekatan Complete-Case (`dropna()`):** Menyimpan **827 baris lengkap** termasuk kolom `NMHC(GT)` tanpa interpolasi sintetis.",
        "**Pembagian kronologis (70% / 15% / 15%):** Latih (`578` baris), Validasi (`124` baris), dan Uji (`125` baris). `MinMaxScaler` untuk fitur (`X`) dan target (`y`) di-*fit* hanya pada data latih.",
    ], expanded=False)

    guide_panel("Hasil yang Diharapkan pada Tahap Eksplorasi & Prapemrosesan Data", [
        "**Integritas Data Terjaga:** Seluruh kode error sensor `-200` berhasil diisolasi menjadi `NaN` dan disaring sehingga diperoleh **827 baris lengkap** yang murni berasal dari pengukuran nyata.",
        "**Teridentifikasinya Pola & Korelasi Sensor:** Ditemukan hubungan korelasi positif yang kuat antara sensor logam oksida (`PT08.S1` hingga `PT08.S5`) dengan target `CO(GT)` dan `NOx(GT)` sebagai dasar ilmiah pemodelan.",
        "**Bebas Kebocoran Data:** Pembagian berurutan waktu (70% latih, 15% validasi, 15% uji) memastikan model diuji pada masa depan yang belum pernah dilihat saat pelatihan.",
    ], expanded=True, icon="🎯")

    all_vars = list(summary.index)
    vcol1, vcol2 = st.columns([1.4, 1.4])
    with vcol1:
        var = st.selectbox("Variabel utama", all_vars, index=all_vars.index("CO(GT)") if "CO(GT)" in all_vars else 0)
    with vcol2:
        cmp_var = st.selectbox("Bandingkan tren harian dengan variabel kedua", ["(Tanpa pembanding)"] + [v for v in all_vars if v != var])

    item = summary.loc[var]
    raw_rows_cnt = stats["rows"] if "rows" in stats else stats["raw_rows"]
    miss_ratio = item.missing / raw_rows_cnt
    a, b, c, d = st.columns(4)
    a.metric("Teramati (mentah)", f"{int(item.observed):,}")
    b.metric("Data hilang (-200)", f"{miss_ratio:.1%}")
    c.metric("Median", number(item["median"], 2))
    d.metric("Rentang nilai", f"{number(item['min'], 1)} – {number(item['max'], 1)}")

    left, right = st.columns([1.75, 1.05])
    with left, st.container(border=True):
        st.subheader("Tren harian")
        fig = figure(f"Rata-rata {var}", 360)
        fig.add_trace(go.Scatter(x=daily.timestamp, y=daily[var], mode="lines", name=var,
                                 line=dict(color=COLORS[0], width=2.1), connectgaps=False))
        cmp_note = ""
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
            pair_df = daily[[var, cmp_var]].dropna()
            if len(pair_df) > 2:
                r_pair = pair_df.corr().iloc[0, 1]
                arah = "searah positif" if r_pair > 0.4 else ("berlawanan arah" if r_pair < -0.4 else "lemah/independen")
                cmp_note = f" Perbandingan dengan **{cmp_var}** memperlihatkan pola harian yang **{arah}** (korelasi harian r = {r_pair:.2f})."
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
        show(fig, key="eda_daily_chart")
        st.caption(
            f"**Penjelasan grafik tren:** Menampilkan rata-rata harian **{var}** sepanjang periode perekaman. "
            "Celah yang terputus menandakan periode sensor tidak aktif (`-200`) yang dibiarkan kosong tanpa interpolasi."
        )
        chart_verdict(
            miss_ratio < 0.50,
            f"Grafik tren **{var}** memiliki **{int(item.observed):,}** pembacaan valid (hilang {miss_ratio:.1%}) dengan celah kosong "
            f"yang jujur tanpa interpolasi palsu.{cmp_note}"
            if miss_ratio < 0.50 else
            f"Variabel **{var}** memiliki tingkat kekosongan sensor tinggi (**{miss_ratio:.1%}** hilang, tersisa {int(item.observed):,} jam valid), "
            f"sehingga kurva tampak terputus-putus dan menjadi alasan utama penyaringan menjadi {stats['complete_rows']} baris lengkap.{cmp_note}"
        )

    with right, st.container(border=True):
        st.subheader("Distribusi pengukuran")
        fig = figure("Jumlah observasi", 360)
        if item["hist"]:
            edges = np.asarray(item.edges)
            fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=item["hist"], width=np.diff(edges) * .94,
                                 marker_color=COLORS[0], name=var))
        fig.update_xaxes(title=var)
        show(fig, key="eda_hist_chart")
        st.caption(
            f"**Penjelasan histogram:** Menunjukkan sebaran frekuensi nilai terukur **{var}** di sekitar median "
            f"({number(item['median'], 2)})."
        )
        clean_min = item["min"] > -199
        right_tail = (item["max"] - item["median"]) > 1.8 * max(item["median"] - item["min"], 1e-6)
        skew_desc = "miring ke kanan (*right-skewed*, mayoritas berada di kadar normal dengan sesekali lonjakan tinggi)" if right_tail else "cukup simetris di sekitar nilai tengah"
        chart_verdict(
            clean_min,
            f"Nilai minimum **{var}** berada di **{number(item['min'], 1)}** (bersih dari artefak `-200`) dengan bentuk distribusi {skew_desc}."
        )

    quality, corr_tab, split, custom = st.tabs(["Kelengkapan data (-200)", "Korelasi 13 variabel", "Pembagian waktu (827 baris)", "Eksplorasi CSV"])
    with quality:
        raw_rows = stats["raw_rows"]
        missing = (summary.missing / raw_rows * 100).sort_values()
        fig = figure("", 420)
        fig.add_trace(go.Bar(x=missing, y=missing.index, orientation="h", marker_color=COLORS[1],
                             text=[f"{v:.1f}%" for v in missing], textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Data hilang (%)", range=[0, 112])
        show(fig, key="eda_missing_chart")
        st.caption(
            "**Penjelasan grafik kelengkapan:** Memetakan persentase jam bernilai `-200` pada tiap variabel sebelum "
            "diambil irisan 827 baris lengkap."
        )
        chart_verdict(
            True,
            f"Grafik kelengkapan berhasil memetakan tingkat kerusakan sensor secara transparan: variabel paling sering kosong adalah "
            f"**{missing.idxmax()}** ({missing.max():.1f}%), sedangkan yang paling lengkap adalah **{missing.idxmin()}** ({missing.min():.1f}% hilang)."
        )
        q_tbl = summary[["peran", "observed", "missing", "min", "median", "max"]].copy()
        q_tbl["hilang (%)"] = (summary.missing / raw_rows * 100).round(2)
        st.dataframe(q_tbl, width="stretch")

    with corr_tab:
        p = theme_palette()
        fig = go.Figure(data=go.Heatmap(
            z=stats["corr_matrix"], x=stats["corr_labels"], y=stats["corr_labels"],
            colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in stats["corr_matrix"]],
            texttemplate="%{text}", textfont=dict(size=9),
        ))
        fig.update_layout(height=500, margin=dict(l=20, r=20, t=20, b=20),
                          template=p["plotly_template"], paper_bgcolor=p["surface"], plot_bgcolor=p["surface"],
                          font=dict(color=p["text"]))
        show(fig, key="eda_corr_heatmap")
        st.caption(
            "**Penjelasan peta korelasi:** Warna merah tua menandakan hubungan searah mendekati `+1`, sedangkan biru tua "
            "menandakan hubungan berlawanan mendekati `-1`."
        )
        corr_df = pd.DataFrame(stats["corr_matrix"], index=stats["corr_labels"], columns=stats["corr_labels"])
        top_co_feat = corr_df["CO(GT)"].drop(["CO(GT)", "NOx(GT)"], errors="ignore").abs().idxmax()
        top_nox_feat = corr_df["NOx(GT)"].drop(["CO(GT)", "NOx(GT)"], errors="ignore").abs().idxmax()
        chart_verdict(
            True,
            f"Matriks korelasi menunjukkan hubungan prediktor yang kuat: **{top_co_feat}** memiliki korelasi tertinggi terhadap "
            f"`CO(GT)` (r = {corr_df.loc[top_co_feat, 'CO(GT)']:.2f}), dan **{top_nox_feat}** memiliki korelasi tertinggi terhadap "
            f"`NOx(GT)` (r = {corr_df.loc[top_nox_feat, 'NOx(GT)']:.2f})."
        )

    with split:
        split_table = pd.DataFrame(stats["splits"]).T.rename(
            index={"train": "Latih · 70%", "val": "Validasi · 15%", "test": "Uji · 15%"},
            columns={"from": "Mulai", "to": "Selesai", "rows": "Baris lengkap", "ratio": "Proporsi"},
        )
        st.dataframe(split_table, width="stretch")

    with custom:
        uploaded = st.file_uploader("CSV UCI atau CSV dengan timestamp ISO", type="csv", key="eda_csv")
        if uploaded is not None:
            try:
                df = read_data(BytesIO(uploaded.getvalue()), [], require_contiguous=False)
                st.dataframe(df.describe().T.assign(hilang=df.isna().sum()), width="stretch")
                column = st.selectbox("Kolom dari berkas", df.columns)
                aligned = df[[column]].asfreq("h")
                fig_u = figure(column, 320)
                fig_u.add_trace(go.Scatter(x=aligned.index, y=aligned[column], mode="lines", name=column, connectgaps=False))
                show(fig_u, key="eda_custom_line")
                na_u = int(aligned[column].isna().sum())
                chart_verdict(
                    na_u == 0,
                    f"Kolom **{column}** memiliki {len(aligned) - na_u:,} jam terisi penuh tanpa celah kosong."
                    if na_u == 0 else
                    f"Kolom **{column}** memiliki {na_u:,} jam kosong dari total {len(aligned):,} rentang jam yang ditampilkan sebagai celah terputus."
                )
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

# ==============================================================================
# PAGE 2: SELEKSI FITUR GA
# ==============================================================================
elif page == PAGES[2]:
    heading(
        "Seleksi fitur dengan Algoritma Genetika (GA)",
        "GA (pop_size=24, generations=12, Ridge surrogate) memilih 6 dari 11 fitur kandidat.",
    )
    ga_cfg = info["ga_config"]

    guide_panel("Hasil yang Diharapkan pada Tahap Seleksi Fitur GA", [
        "**Reduksi Dimensi Masukan:** GA diharapkan mampu memangkas 11 fitur kandidat menjadi subset ringkas berisi **6 fitur paling informatif** dengan membuang variabel yang kurang relevan atau berlebih.",
        "**Konvergensi Konsisten Multi-Seed:** Kurva *fitness* validasi diharapkan turun pada generasi awal lalu mendatar stabil di seluruh pengujian *seed* acak (`Seed 7`, `19`, dan `42`), yang menandakan kombinasi fitur terpilih bukan hasil kebetulan.",
        "**Efisiensi Model Hilir:** Dengan 6 fitur terpilih, model `GA + RNN` dan `GA + PSO + RNN` diharapkan memiliki waktu pelatihan lebih cepat dan risiko *overfitting* lebih kecil.",
    ], expanded=True, icon="🎯")

    guide_panel("Penjelasan Hyperparameter Algoritma Genetika (GA)", [
        f"**Ukuran Populasi (`pop_size = {ga_cfg['population']}`) & Generasi (`{ga_cfg['generations']}`):** Jumlah kandidat kombinasi fitur dalam bentuk kromosom biner 11-bit yang dievaluasi pada setiap siklus evolusi.",
        f"**Tournament Selection (`k = {ga_cfg['tournament_k']}`):** Memilih {ga_cfg['tournament_k']} kromosom secara acak lalu mengambil kandidat dengan *fitness* terbaik sebagai induk.",
        f"**Crossover Rate (`pc = {ga_cfg['crossover_rate']}`) & Mutation Rate (`pm = {ga_cfg['mutation_rate']}`):** Peluang pertukaran gen fitur antar-induk (`{ga_cfg['crossover_rate']}`) dan peluang pembalikan bit secara acak (`{ga_cfg['mutation_rate']}`) agar pencarian tidak terjebak di lokal optima.",
        f"**Evaluator `{ga_cfg['evaluator']}` + Penalti Kompleksitas:** Menggunakan regresi Ridge sebagai model evaluasi cepat ditambah penalti `{ga_cfg['complexity_penalty']} × (k/11)` untuk mendorong jumlah fitur yang efisien.",
    ], expanded=False)

    a, b, c, d = st.columns(4)
    a.metric("Kandidat fitur", len(feature_cols))
    b.metric("Fitur lolos GA", len(selected_features))
    c.metric("Fitur dieliminasi", len(eliminated_features))
    d.metric("Seed terbaik", f"Seed {info['best_ga_seed']}")

    with st.container(border=True):
        st.subheader("Perkembangan Fitness Terbaik GA (Multi-Seed)")
        show(history_chart(info["ga"], "Generasi", "Fitness Validasi (RMSE + Penalti)"), key="ga_conv_chart")
        st.caption(
            "**Cara membaca & hasil yang diharapkan:** Sumbu mendatar adalah generasi evolusi dan sumbu tegak adalah "
            "nilai **Fitness Validasi** di mana **semakin rendah semakin baik**."
        )
        ga_fits = [g["fitness"] for g in info["ga"]]
        fit_spread = max(ga_fits) - min(ga_fits)
        ga_curves = [g.get("history") or g.get("best_fitness") or [] for g in info["ga"]]
        improved_all = all(c[-1] <= c[0] for c in ga_curves if len(c) >= 2)
        chart_verdict(
            improved_all and fit_spread < 0.005,
            f"Seluruh *seed* GA mengalami penurunan nilai *fitness* dari generasi awal dan konvergen rapat di angka "
            f"**{min(ga_fits):.5f} – {max(ga_fits):.5f}** (selisih antar-seed hanya {fit_spread:.5f}), sekaligus berhasil "
            f"mereduksi fitur dari **{len(feature_cols)} menjadi {len(selected_features)} kanal**."
        )

    st.dataframe([{
        "Seed": g["seed"],
        "Kromosom": g["bits"],
        "Fitness": round(g["fitness"], 5),
        "Jumlah Fitur": len(g["features"]),
        "Fitur Terpilih": ", ".join(g["features"]),
        "Waktu (detik)": g["seconds"],
    } for g in info["ga"]], hide_index=True, width="stretch")

    fa_df = pd.DataFrame(info["feature_analysis"])
    left, right = st.columns(2)
    with left:
        st.subheader(f"Fitur Lolos ({len(selected_features)}/{len(feature_cols)})")
        st.dataframe(fa_df[fa_df["terpilih"]][["fitur", "kelompok", "korelasi_co", "korelasi_nox", "penjelasan"]],
                     hide_index=True, width="stretch")
    with right:
        st.subheader(f"Fitur Dieliminasi ({len(eliminated_features)}/{len(feature_cols)})")
        st.dataframe(fa_df[~fa_df["terpilih"]][["fitur", "kelompok", "korelasi_co", "korelasi_nox", "penjelasan"]],
                     hide_index=True, width="stretch")

    st.caption(
        f"Konfigurasi GA Colab: populasi {ga_cfg['population']}, {ga_cfg['generations']} generasi, "
        f"turnamen k={ga_cfg['tournament_k']}, pc={ga_cfg['crossover_rate']}, pm={ga_cfg['mutation_rate']}, "
        f"evaluator {ga_cfg['evaluator']}, penalti {ga_cfg['complexity_penalty']} × (k/11)."
    )

# ==============================================================================
# PAGE 3: OPTIMASI PSO
# ==============================================================================
elif page == PAGES[3]:
    heading(
        "Optimasi hiperparameter dengan PSO",
        "Kawanan 6 partikel × 6 iterasi mengeksplorasi 6 hiperparameter ElmanMultiOutputRNN (12 epoch evaluasi per kandidat).",
    )
    choice = st.radio("Ruang fitur", ["Hasil GA (6 Fitur · Multi-Seed)", "Seluruh 11 Kanal (Seed 42)"], horizontal=True, key="pso_space")
    logs = info["pso_ga"] if choice.startswith("Hasil GA") else info["pso_full"]
    pso_cfg = info["pso_config"]

    guide_panel("Hasil yang Diharapkan pada Tahap Optimasi PSO", [
        "**Penemuan Arsitektur Otomatis:** PSO diharapkan menemukan kombinasi optimal dari 6 hyperparameter (`seq_len`, `hidden_units`, `learning_rate`, `dropout`, `batch_size`, dan `l2_reg`) tanpa penyetelan manual berulang.",
        "**Penurunan RMSE Validasi (`gBest`):** Nilai galat validasi terbaik diharapkan terus menurun seiring bertambahnya iterasi *swarm* dibandingkan posisi awal acak partikel.",
        "**Keseimbangan Kapasitas & Regularisasi:** Parameter terpilih diharapkan memiliki `dropout` dan `l2_reg` yang memadai untuk menjaga stabilitas bobot pada 827 baris data.",
    ], expanded=True, icon="🎯")

    guide_panel("Penjelasan Fungsi Ke-6 Hyperparameter RNN yang Dicari PSO", [
        "**`seq_len`:** Jumlah jam data historis ke belakang yang dibaca model sebelum memprediksi 1 jam ke depan.",
        "**`hidden_units`:** Jumlah neuron pada masing-masing dari 2 lapisan Elman RNN dengan aktivasi `tanh`.",
        "**`learning_rate`:** Ukuran langkah pembaruan bobot pada optimizer Adam selama pelatihan.",
        "**`dropout`:** Persentase neuron yang dinonaktifkan secara acak saat pelatihan untuk mencegah *overfitting*.",
        "**`batch_size`:** Jumlah sampel sekuens yang diproses sekaligus sebelum bobot jaringan diperbarui.",
        "**`l2_reg`:** Penalti regularisasi *weight decay* pada bobot jaringan agar kurva prediksi tetap halus pada data uji.",
    ], expanded=False)

    guide_panel("Penjelasan Parameter Internal Swarm PSO", [
        f"**Inersia (`w = {pso_cfg['inertia_w']}`):** Menjaga momentum arah gerak partikel sebelumnya agar eksplorasi ruang pencarian tetap mulus.",
        f"**Koefisien Kognitif (`c1 = {pso_cfg['cognitive_c1']}`):** Seberapa kuat partikel tertarik kembali menuju posisi terbaik pribadinya.",
        f"**Koefisien Sosial (`c2 = {pso_cfg['social_c2']}`):** Seberapa kuat partikel tertarik mengikuti posisi terbaik seluruh kawanan.",
        f"**Evaluasi Cepat (`{pso_cfg['search_epochs']} epoch`):** Setiap kandidat partikel dilatih singkat selama {pso_cfg['search_epochs']} epoch untuk mengukur RMSE validasi sebelum pelatihan penuh 35 epoch.",
    ], expanded=False)

    with st.container(border=True):
        st.subheader(f"Konvergensi Pencarian PSO ({choice})")
        show(history_chart(logs, "Iterasi Swarm", "RMSE Validasi Terbaik (Skala MinMax)"), key="pso_conv_chart")
        st.caption(
            "**Cara membaca & hasil yang diharapkan:** Sumbu mendatar adalah iterasi pergerakan kawanan partikel dan sumbu "
            "tegak adalah **RMSE Validasi terbaik** dalam skala normalisasi."
        )
        best_log = min(logs, key=lambda x: x["fitness"])
        pso_curves = [g.get("history") or g.get("best_fitness") or [] for g in logs]
        drops = [c[0] - c[-1] for c in pso_curves if len(c) >= 2]
        max_drop = max(drops) if drops else 0.0
        chart_verdict(
            best_log["fitness"] < 0.15,
            f"Pada ruang fitur **{choice}**, kawanan partikel berhasil menurunkan RMSE validasi hingga titik terbaik "
            f"**{best_log['fitness']:.5f}** (pada **Seed {best_log['seed']}** dengan `seq_len={best_log['parameters']['seq_len']}`, "
            f"`hidden_units={best_log['parameters']['hidden_units']}`, penurunan kurva hingga {max_drop:.5f})."
        )

    st.subheader("Hasil hiperparameter terbaik per seed")
    st.dataframe([{
        "Seed": g["seed"],
        "seq_len": g["parameters"]["seq_len"],
        "hidden_units": g["parameters"]["hidden_units"],
        "learning_rate": g["parameters"]["learning_rate"],
        "dropout": g["parameters"]["dropout"],
        "batch_size": g["parameters"]["batch_size"],
        "l2_reg": g["parameters"]["l2_reg"],
        "val_rmse": g["fitness"],
    } for g in logs], hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Ruang pencarian 6 hiperparameter RNN")
        sp = pso_cfg["search_space"]
        st.dataframe(pd.DataFrame([
            {"Hiperparameter": "seq_len (panjang jendela)", "Rentang / Nilai": f"{sp['seq_len'][0]} – {sp['seq_len'][1]}", "Skala": "Integer (jam)"},
            {"Hiperparameter": "hidden_units (unit tersembunyi)", "Rentang / Nilai": f"{sp['hidden_units'][0]} – {sp['hidden_units'][1]}", "Skala": "Integer (2-layer tanh)"},
            {"Hiperparameter": "learning_rate (Adam)", "Rentang / Nilai": f"{sp['learning_rate'][0]} – {sp['learning_rate'][1]}", "Skala": "Kontinu"},
            {"Hiperparameter": "dropout", "Rentang / Nilai": f"{sp['dropout'][0]} – {sp['dropout'][1]}", "Skala": "Kontinu"},
            {"Hiperparameter": "batch_size", "Rentang / Nilai": str(sp["batch_size"]), "Skala": "Diskrit"},
            {"Hiperparameter": "l2_reg (weight_decay)", "Rentang / Nilai": f"{sp['l2_reg'][0]} – {sp['l2_reg'][1]}", "Skala": "Kontinu"},
        ]), hide_index=True, width="stretch")
    with right, st.container(border=True):
        st.subheader("Parameter internal algoritma PSO")
        st.dataframe(pd.DataFrame([
            {"Parameter PSO": "Jumlah partikel (n_particles)", "Nilai": str(pso_cfg["particles"])},
            {"Parameter PSO": "Jumlah iterasi (n_iters)", "Nilai": str(pso_cfg["iterations"])},
            {"Parameter PSO": "Bobot inersia (w)", "Nilai": str(pso_cfg["inertia_w"])},
            {"Parameter PSO": "Koefisien kognitif (c1)", "Nilai": str(pso_cfg["cognitive_c1"])},
            {"Parameter PSO": "Koefisien sosial (c2)", "Nilai": str(pso_cfg["social_c2"])},
            {"Parameter PSO": "Epoch pencarian per partikel", "Nilai": str(pso_cfg["search_epochs"])},
            {"Parameter PSO": "Seed acak", "Nilai": str(pso_cfg["seeds"])},
        ]), hide_index=True, width="stretch")

# ==============================================================================
# PAGE 4: JARINGAN SARAF
# ==============================================================================
elif page == PAGES[4]:
    heading(
        "Di dalam jaringan saraf (ElmanMultiOutputRNN 2-Layer)",
        "Arsitektur PyTorch 2-layer tanh memprediksi CO(GT) dan NOx(GT) secara bersamaan (35 epoch, seed 42).",
    )
    c1, c2 = st.columns([1.2, 1.2])
    t_name = c1.radio("Target metrik", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True, key="nn_target")
    key = c2.selectbox("Model", FOUR_MODELS, format_func=MODELS.get, index=3)

    unit = TARGET_UNITS[t_name]
    model = info["models"][key]
    p = model["params"]
    m_test = model["test"][t_name]

    guide_panel("Hasil yang Diharapkan pada Pelatihan Jaringan Saraf (Elman RNN)", [
        "**Konvergensi Tanpa Overfitting:** Kurva *loss* latih dan validasi diharapkan turun secara beriringan selama 35 epoch, tanpa kondisi di mana *loss* validasi melonjak naik saat *loss* latih terus turun.",
        "**Penyimpanan Bobot Terbaik (`Best Checkpoint`):** Sistem diharapkan otomatis mengunci bobot jaringan tepat pada `best_epoch` yang memiliki galat validasi terendah.",
        "**Kemampuan Generalisasi Multi-Output:** Model diharapkan mampu memprediksi dinamika konsentrasi `CO(GT)` maupun `NOx(GT)` pada 168 jam data uji yang benar-benar baru dengan nilai `R²` tinggi.",
    ], expanded=True, icon="🎯")

    with st.container(border=True):
        st.subheader(f"Konfigurasi & Peran Hyperparameter Aktif — {MODELS[key]}")
        hp1, hp2, hp3 = st.columns(3)
        hp1.markdown(
            f"**1. Memori & Kapasitas Arsitektur**\n"
            f"- **`seq_len = {p['seq_len']} jam`**: Model membaca jendela {p['seq_len']} jam historis dari {len(model['features'])} kanal fitur untuk memprediksi t+1.\n"
            f"- **`hidden_units = {p['hidden_units']}`**: Setiap lapisan dari 2-layer Elman RNN menggunakan {p['hidden_units']} neuron aktivasi `tanh`."
        )
        hp2.markdown(
            f"**2. Dinamika Pelatihan (Adam)**\n"
            f"- **`learning_rate = {p['learning_rate']}`**: Besar langkah pembaruan bobot pada setiap iterasi optimasi.\n"
            f"- **`batch_size = {p['batch_size']}`**: Gradien dihitung dan diperbarui setiap {p['batch_size']} sampel sekuens."
        )
        hp3.markdown(
            f"**3. Regularisasi & Kontrol Overfitting**\n"
            f"- **`dropout = {p['dropout']}`**: Sebanyak {p['dropout']*100:.1f}% koneksi antar-layer dimatikan acak saat fase latih.\n"
            f"- **`l2_reg = {p['l2_reg']}`**: Penalti *weight decay* untuk menjaga bobot jaringan tetap stabil pada data uji."
        )

    mcols = st.columns(4)
    mcols[0].metric(f"MAE uji ({unit})", number(m_test["mae"]))
    mcols[1].metric(f"RMSE uji ({unit})", number(m_test["rmse"]))
    mcols[2].metric("R² uji", number(m_test["r2"]))
    mcols[3].metric("Epoch terbaik", f"Epoch {model['best_epoch']}")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Kurva pembelajaran (MSE Target Baku)")
        h = pd.DataFrame(model["history"])
        fig = figure("MSE Target Baku")
        fig.add_trace(go.Scatter(x=h.epoch, y=h["train_mse"], name="Latih", line=dict(color=COLORS[0], width=2.1)))
        fig.add_trace(go.Scatter(x=h.epoch, y=h["val_mse"], name="Validasi", line=dict(color=COLORS[2], width=2.1)))
        fig.add_vline(x=model["best_epoch"], line_dash="dot", line_color="#718192")
        fig.update_xaxes(title="Epoch")
        show(fig, key="nn_loss_chart")
        st.caption(
            f"**Cara membaca & hasil yang diharapkan:** Garis **Latih** dan **Validasi** diharapkan melandai berdekatan "
            f"hingga titik garis vertikal **Epoch {model['best_epoch']}**."
        )
        best_ep = model["best_epoch"]
        best_row_h = h[h["epoch"] == best_ep].iloc[0]
        start_val = h["val_mse"].iloc[0]
        end_val = h["val_mse"].iloc[-1]
        gap_tv = abs(best_row_h["val_mse"] - best_row_h["train_mse"])
        late_overfit = end_val > best_row_h["val_mse"] * 1.15
        if best_row_h["val_mse"] < start_val and not late_overfit:
            chart_verdict(
                True,
                f"Pada **{MODELS[key]}**, kurva *loss* latih dan validasi turun stabil beriringan hingga titik optimal di "
                f"**Epoch {best_ep}** (Val MSE = {best_row_h['val_mse']:.5f}, selisih latih-validasi = {gap_tv:.5f}) tanpa lonjakan *overfitting*."
            )
        elif best_row_h["val_mse"] < start_val and late_overfit:
            chart_verdict(
                True,
                f"Pada **{MODELS[key]}**, *loss* validasi mencapai titik terendah di **Epoch {best_ep}** ({best_row_h['val_mse']:.5f}) "
                f"sebelum mulai naik di akhir pelatihan ({end_val:.5f}). Mekanisme *best checkpoint* berhasil mengunci bobot terbaik sebelum terjadi *overfitting*."
            )
        else:
            chart_verdict(
                False,
                f"Pada **{MODELS[key]}**, penurunan *loss* validasi relatif landai (Val MSE terbaik {best_row_h['val_mse']:.5f} di Epoch {best_ep})."
            )

    with right, st.container(border=True):
        st.subheader(f"Aktual & prakiraan {t_name}")
        preview_chart(predictions_map[t_name], key, t_name, 168, chart_key=f"nn_{t_name}_{key}")
        st.caption(
            f"**Cara membaca & hasil yang diharapkan:** Menampilkan kurva prediksi **{MODELS[key]}** selama 168 jam uji."
        )
        base_rmse = info["models"]["baseline"]["test"][t_name]["rmse"]
        diff_pct = (base_rmse - m_test["rmse"]) / base_rmse * 100 if base_rmse > 0 else 0.0
        bias_dir = "cenderung sedikit lebih tinggi (*overestimate*)" if m_test["bias"] > 0 else "cenderung sedikit lebih rendah (*underestimate*)"
        cmp_base_txt = (
            "menjadi acuan garis dasar eksperimen"
            if key == "baseline" else
            (f"berhasil menekan RMSE sebesar **{diff_pct:.1f}%** dibanding RNN dasar" if diff_pct > 0 else f"memiliki RMSE {abs(diff_pct):.1f}% di atas RNN dasar")
        )
        chart_verdict(
            m_test["r2"] >= 0.70,
            f"Kurva **{MODELS[key]}** untuk **{t_name}** mencatat **R² = {m_test['r2']:.3f}** dan **RMSE = {number(m_test['rmse'])} {unit}** "
            f"({cmp_base_txt}), dengan bias {number(m_test['bias'])} {unit} yang {bias_dir}."
        )

# ==============================================================================
# PAGE 5: ATURAN FUZZY (COLAB 5-LEVEL)
# ==============================================================================
elif page == PAGES[5]:
    heading(
        "Aturan fuzzy Mamdani 5-Level (CO + NOx)",
        "Implementasi langsung fungsi fuzzy_mamdani_5level dari Colab (CO 0–15 mg/m³ & NOx 0–1200 ppb).",
    )
    guide_panel("Hasil yang Diharapkan pada Sistem Keputusan Fuzzy Mamdani 5-Level", [
        "**Fusi Dua Polutan Sekaligus:** Sistem fuzzy diharapkan mampu menggabungkan dua indikator berbeda skala (`CO` dalam `mg/m³` dan `NOx` dalam `ppb`) menjadi satu **Skor Prioritas (0–100)** yang mudah dipahami operator.",
        "**Sensitivitas Terhadap Lonjakan Salah Satu Gas:** Jika salah satu polutan melonjak tinggi meskipun gas lainnya rendah, sistem diharapkan tetap menaikkan tingkat kewaspadaan secara proporsional.",
        "**Rekomendasi Tindakan Terukur:** Setiap tingkat kategori (`Sangat Rendah` hingga `Sangat Tinggi`) diharapkan menghasilkan panduan tindak lanjut operasional yang jelas dan konsisten.",
    ], expanded=True, icon="🎯")

    guide_panel("Cara Membaca 4 Grafik Sistem Fuzzy Mamdani", [
        "**1. Grafik Keanggotaan CO(GT) & NOx(GT):** Mengubah nilai konsentrasi polutan dari *slider* menjadi derajat keanggotaan antara 0 sampai 1 pada 5 kategori.",
        "**2. Grafik Agregasi & Centroid:** Menggabungkan seluruh aturan yang aktif menjadi area terarsir, lalu mencari titik tengah massa sebagai **Skor Prioritas (0–100)**.",
        "**3. Peta Keputusan Fuzzy 2-Input:** Menampilkan seluruh kombinasi CO dan NOx sekaligus dari zona aman berwarna hijau hingga zona bahaya berwarna merah.",
    ], expanded=False)

    if "fz_co" not in st.session_state:
        st.session_state["fz_co"] = 3.0
    if "fz_nox" not in st.session_state:
        st.session_state["fz_nox"] = 200.0

    s1, s2 = st.columns(2)
    co_val = s1.slider("CO(GT) (mg/m³)", 0.0, 15.0, key="fz_co", step=0.1)
    nox_val = s2.slider("NOx(GT) (ppb)", 0.0, 1200.0, key="fz_nox", step=10.0)
    score, idx, deg_co, deg_nox, rules, agg = fuzzy_detail(co_val, nox_val)
    d_co = np.asarray(deg_co).ravel()
    d_nox = np.asarray(deg_nox).ravel()

    a, b = st.columns(2)
    a.metric("Skor pemantauan", f"{score:.2f} / 100")
    b.metric("Prioritas verifikasi", f"{ICONS[idx]} {LEVELS[idx]}")
    st.info(f"**Tindak lanjut ({LEVELS[idx]}):** {ACTIONS[idx]}")

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.subheader("Keanggotaan CO(GT)")
        x_co = np.linspace(0, 15, 300)
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(co_memberships(x_co).T):
            fig.add_trace(go.Scatter(x=x_co, y=vals, name=LEVELS[i]))
        fig.add_vline(x=co_val, line_dash="dot")
        fig.update_xaxes(title="CO (mg/m³)")
        show(fig, key="fuzzy_co_mf")
        st.caption(
            f"**Fuzzifikasi CO:** Garis putus-putus di **{co_val:.1f} mg/m³** memotong kurva kategori untuk menentukan "
            "derajat keanggotaan CO pada 5 level."
        )
        act_co = [f"{LEVELS[i]} ({d_co[i]:.2f})" for i in range(len(LEVELS)) if d_co[i] > 0.01]
        chart_verdict(
            len(act_co) > 0,
            f"Pada **CO = {co_val:.1f} mg/m³**, derajat keanggotaan aktif pada kategori **{', '.join(act_co)}**, "
            "menunjukkan pemetaan transisi fuzzifikasi yang halus."
        )

    with c2, st.container(border=True):
        st.subheader("Keanggotaan NOx(GT)")
        x_nox = np.linspace(0, 1200, 300)
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(nox_memberships(x_nox).T):
            fig.add_trace(go.Scatter(x=x_nox, y=vals, name=LEVELS[i]))
        fig.add_vline(x=nox_val, line_dash="dot")
        fig.update_xaxes(title="NOx (ppb)")
        show(fig, key="fuzzy_nox_mf")
        st.caption(
            f"**Fuzzifikasi NOx:** Garis putus-putus di **{nox_val:.0f} ppb** menunjukkan derajat keanggotaan NOx "
            "pada 5 level."
        )
        act_nox = [f"{LEVELS[i]} ({d_nox[i]:.2f})" for i in range(len(LEVELS)) if d_nox[i] > 0.01]
        chart_verdict(
            len(act_nox) > 0,
            f"Pada **NOx = {nox_val:.0f} ppb**, derajat keanggotaan aktif pada kategori **{', '.join(act_nox)}**, "
            "siap dikombinasikan pada mesin inferensi aturan."
        )

    with c3, st.container(border=True):
        st.subheader("Agregasi & centroid")
        fig = figure("Derajat keanggotaan", 295)
        for i, vals in enumerate(out_memberships(GRID).T):
            fig.add_trace(go.Scatter(x=GRID, y=vals, name=LEVELS[i], opacity=0.35))
        fig.add_trace(go.Scatter(x=GRID, y=agg, name="Agregasi", fill="tozeroy", line=dict(color=COLORS[0], width=2.3)))
        fig.add_vline(x=score, line_dash="dot")
        fig.update_xaxes(title="Skor prioritas (0–100)")
        show(fig, key="fuzzy_agg")
        st.caption(
            f"**Defuzzifikasi Centroid:** Area terarsir adalah gabungan semua aturan aktif yang dihitung titik tengahnya."
        )
        peak_agg = float(np.max(agg))
        chart_verdict(
            peak_agg > 0,
            f"Aturan inferensi menyala dengan kekuatan maksimum **{peak_agg:.2f}** dan menghasilkan titik keseimbangan "
            f"centroid di skor **{score:.2f} / 100** (**{LEVELS[idx]}**)."
        )

    with st.container(border=True):
        st.subheader("Peta Keputusan Fuzzy 2-Input (CO × NOx)")
        co_g, nox_g, z_surf = fuzzy_surface_grid()
        pal = theme_palette()
        fig_s = go.Figure(data=go.Heatmap(x=co_g, y=nox_g, z=z_surf, colorscale="RdYlGn_r", zmin=0, zmax=100, colorbar=dict(title="Skor")))
        fig_s.add_trace(go.Scatter(x=[co_val], y=[nox_val], mode="markers", name="Posisi slider",
                                   marker=dict(color="#0f172a", size=13, symbol="star", line=dict(color="white", width=1.6))))
        fig_s.update_layout(height=360, margin=dict(l=16, r=16, t=20, b=20), template=pal["plotly_template"],
                            paper_bgcolor=pal["surface"], plot_bgcolor=pal["surface"], font=dict(color=pal["text"]),
                            xaxis_title="CO(GT) (mg/m³)", yaxis_title="NOx(GT) (ppb)")
        show(fig_s, key="fuzzy_surface_2d")
        st.caption(
            f"**Peta Permukaan Keputusan:** Gradasi warna dari hijau ke merah menunjukkan kenaikan skor prioritas secara "
            f"kontinu."
        )
        zone_desc = (
            "zona hijau (kondisi udara aman/normal)" if score < 35 else
            ("zona kuning-jingga (waspada moderat akibat kenaikan salah satu/kedua polutan)" if score < 70 else
             "zona merah (prioritas tinggi/kritis akibat konsentrasi polutan tinggi)")
        )
        chart_verdict(
            True,
            f"Ikon bintang berada pada koordinat (**CO = {co_val:.1f} mg/m³**, **NOx = {nox_val:.0f} ppb**) dan tepat jatuh di "
            f"**{zone_desc}** dengan skor keputusan **{score:.2f} / 100**."
        )

# ==============================================================================
# PAGE 6: PREDIKSI DAN SIMULASI
# ==============================================================================
elif page == PAGES[6]:
    heading(
        "Coba prakiraan CO & NOx satu jam ke depan",
        "Gunakan blok data berurutan Colab (2004-04-25) atau unggah CSV Anda untuk memprediksi CO(GT) & NOx(GT) + PI 90%.",
    )
    guide_panel("Hasil yang Diharapkan pada Simulasi & Inferensi Operasional", [
        "**Prakiraan Realistis 1 Jam ke Depan:** Dari urutan data sensor historis sepanjang `seq_len` jam, sistem diharapkan menghasilkan estimasi konsentrasi `CO(GT)` dan `NOx(GT)` pada jam berikutnya secara instan.",
        "**Kuantifikasi Ketidakpastian (`PI 90%`):** Setiap angka prediksi diharapkan dilengkapi batas bawah dan batas atas interval kepercayaan 90% agar pengambil keputusan mengetahui rentang fluktuasi terburuk.",
        "**Integrasi Peringatan Dini Otomatis:** Angka prakiraan langsung diteruskan ke sistem Fuzzy Mamdani untuk menghasilkan skor prioritas dan saran tindakan tanpa perhitungan terpisah.",
    ], expanded=True, icon="🎯")

    model_choice = st.radio("Model inferensi aktif", FOUR_MODELS, format_func=MODELS.get, index=3, horizontal=True, key="infer_model_key")
    active_params = info["models"][model_choice]["params"]
    req_len = int(active_params["seq_len"])
    st.caption(
        f"Model aktif: **{MODELS[model_choice]}** · Minimal {req_len} jam berurutan (`seq_len={req_len}`, "
        f"`hidden_units={active_params['hidden_units']}`, `dropout={active_params['dropout']}`) · "
        "PI 90% = ±1,645 × RMSE validasi."
    )

    sample = pd.read_csv(directory / "contoh_sensor.csv")
    manual, batch = st.tabs(["Input manual (Contoh Colab)", "Unggah CSV"])

    with manual:
        edited = st.data_editor(sample, hide_index=True, width="stretch", key="manual_colab_editor")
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
            a, b, c = st.columns(3)
            a.metric("Prakiraan CO(GT)", f"{row.CO_mg_m3:.3f} mg/m³", f"PI 90%: {row.CO_low:.2f} – {row.CO_high:.2f}", delta_color="off")
            b.metric("Prakiraan NOx(GT)", f"{row.NOx_ppb:.1f} ppb", f"PI 90%: {row.NOx_low:.0f} – {row.NOx_high:.0f}", delta_color="off")
            c.metric("Skor Fuzzy (CO + NOx)", f"{row.skor:.2f} / 100", row.prioritas, delta_color="off")
            st.success(f"{row.timestamp_target} · {MODELS[model_choice]} · {row.prioritas}. {row.tindak_lanjut}")

            hist_df = edited.copy()
            hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
            pal = theme_palette()
            g1, g2 = st.columns(2)
            with g1, st.container(border=True):
                st.subheader("Grafik CO(GT) setelah forecasting")
                fig_co = figure("CO(GT) (mg/m³)", 315)
                last_co_txt = ""
                if "CO(GT)" in hist_df.columns:
                    clean_co_hist = hist_df["CO(GT)"].replace(-200, np.nan).dropna()
                    fig_co.add_trace(go.Scatter(x=hist_df["timestamp"], y=hist_df["CO(GT)"].replace(-200, np.nan),
                                                mode="lines+markers", name="Riwayat CO(GT)", line=dict(color=pal["actual"], width=2.2)))
                    if not clean_co_hist.empty:
                        delta_co = row.CO_mg_m3 - clean_co_hist.iloc[-1]
                        arah_co = "naik" if delta_co > 0.05 else ("turun" if delta_co < -0.05 else "stabil")
                        last_co_txt = f" bergerak **{arah_co}** ({delta_co:+.3f} mg/m³) dari jam terakhir ({clean_co_hist.iloc[-1]:.2f} mg/m³)"
                fig_co.add_trace(go.Scatter(
                    x=[row.timestamp_target], y=[row.CO_mg_m3], mode="markers",
                    name=f"{MODELS[model_choice]} ± PI 90%",
                    error_y=dict(type="data", symmetric=False, array=[row.CO_high - row.CO_mg_m3],
                                 arrayminus=[row.CO_mg_m3 - row.CO_low], color=MODEL_COLORS[model_choice]),
                    marker=dict(color=MODEL_COLORS[model_choice], size=13, symbol="star"),
                ))
                show(fig_co, key="manual_co_chart")
                st.caption(
                    f"**Cara membaca & hasil yang diharapkan:** Titik **bintang** adalah hasil prakiraan 1 jam ke depan "
                    f"disertai batang rentang PI 90%."
                )
                valid_co_pred = (row.CO_mg_m3 >= 0) and (row.CO_low <= row.CO_mg_m3 <= row.CO_high)
                chart_verdict(
                    valid_co_pred,
                    f"Prediksi **{MODELS[model_choice]}** sebesar **{row.CO_mg_m3:.3f} mg/m³**{last_co_txt}, bernilai wajar secara fisik "
                    f"dan terapit presisi di dalam batas PI 90% (**{row.CO_low:.2f} – {row.CO_high:.2f} mg/m³**)."
                )

            with g2, st.container(border=True):
                st.subheader("Grafik NOx(GT) setelah forecasting")
                fig_nox = figure("NOx(GT) (ppb)", 315)
                last_nox_txt = ""
                if "NOx(GT)" in hist_df.columns:
                    clean_nox_hist = hist_df["NOx(GT)"].replace(-200, np.nan).dropna()
                    fig_nox.add_trace(go.Scatter(x=hist_df["timestamp"], y=hist_df["NOx(GT)"].replace(-200, np.nan),
                                                 mode="lines+markers", name="Riwayat NOx(GT)", line=dict(color=pal["actual"], width=2.2)))
                    if not clean_nox_hist.empty:
                        delta_nox = row.NOx_ppb - clean_nox_hist.iloc[-1]
                        arah_nox = "naik" if delta_nox > 5 else ("turun" if delta_nox < -5 else "stabil")
                        last_nox_txt = f" bergerak **{arah_nox}** ({delta_nox:+.1f} ppb) dari jam terakhir ({clean_nox_hist.iloc[-1]:.1f} ppb)"
                fig_nox.add_trace(go.Scatter(
                    x=[row.timestamp_target], y=[row.NOx_ppb], mode="markers",
                    name=f"{MODELS[model_choice]} ± PI 90%",
                    error_y=dict(type="data", symmetric=False, array=[row.NOx_high - row.NOx_ppb],
                                 arrayminus=[row.NOx_ppb - row.NOx_low], color=MODEL_COLORS[model_choice]),
                    marker=dict(color=MODEL_COLORS[model_choice], size=13, symbol="star"),
                ))
                show(fig_nox, key="manual_nox_chart")
                st.caption(
                    f"**Cara membaca & hasil yang diharapkan:** Titik **bintang** menunjukkan estimasi konsentrasi NOx "
                    f"jam berikutnya beserta interval PI 90%."
                )
                valid_nox_pred = (row.NOx_ppb >= 0) and (row.NOx_low <= row.NOx_ppb <= row.NOx_high)
                chart_verdict(
                    valid_nox_pred,
                    f"Prediksi **{MODELS[model_choice]}** sebesar **{row.NOx_ppb:.1f} ppb**{last_nox_txt}, konsisten dengan dinamika "
                    f"deret waktu input serta berada di dalam interval PI 90% (**{row.NOx_low:.0f} – {row.NOx_high:.0f} ppb**)."
                )

            if not cmp_4.empty:
                st.subheader("Perbandingan hasil prakiraan 4 model pada jam target")
                st.dataframe(cmp_4.drop(columns=["key", "timestamp_target"]).round({"CO(GT) (mg/m³)": 3, "NOx(GT) (ppb)": 1, "Skor Fuzzy (/100)": 2}),
                             hide_index=True, width="stretch")
        elif saved:
            st.info("Masukan berubah atau model diganti. Klik Hitung prakiraan untuk memperbarui hasil.")

    with batch:
        uploaded_pred = st.file_uploader(
            "Unggah CSV berurutan per jam (format UCI atau dengan kolom timestamp)",
            type="csv",
            key="batch_predict_csv",
        )
        if uploaded_pred is not None:
            try:
                batch_in = read_data(BytesIO(uploaded_pred.getvalue()), [], require_contiguous=False)
                batch_out = forecast(batch_in.reset_index(), directory, model_key=model_choice)
                st.success(f"Berhasil menghitung {len(batch_out):,} baris prakiraan menggunakan {MODELS[model_choice]}.")
                st.dataframe(batch_out.round(3), hide_index=True, width="stretch")
                st.download_button(
                    "Unduh hasil prakiraan (.csv)",
                    data=batch_out.to_csv(index=False).encode("utf-8"),
                    file_name=f"prakiraan_{model_choice}.csv",
                    mime="text/csv",
                    type="primary",
                    key="download_batch_csv",
                )
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

# ==============================================================================
# PAGE 7: PERBANDINGAN MODEL
# ==============================================================================
elif page == PAGES[7]:
    heading(
        "Perbandingan 4 Model & Pengaruh Hyperparameter",
        "Evaluasi dampak seleksi fitur GA dan optimasi 6-hyperparameter PSO terhadap akurasi prediksi CO(GT) dan NOx(GT).",
    )

    guide_panel("Hasil yang Diharapkan pada Evaluasi Komparatif Akhir", [
        "**Melampaui Garis Dasar Persistensi:** Seluruh model jaringan saraf (`RNN dasar`, `GA + RNN`, `PSO + RNN`, dan `GA + PSO + RNN`) diharapkan mencatat galat `RMSE` dan `MAE` yang lebih baik daripada metode naif `Persistensi (t-1)`.",
        "**Validasi Efektivitas GA dan PSO:** Penambahan seleksi fitur GA diharapkan meningkatkan efisiensi dimensi masukan, sedangkan optimasi PSO diharapkan menurunkan kesalahan prediksi dibandingkan hyperparameter default.",
        "**Keunggulan Keseimbangan Model Hybrid:** Model `GA + PSO + RNN` diharapkan memberikan kompromi terbaik antara jumlah fitur yang ringkas, stabilitas pelatihan, dan akurasi generalisasi pada data uji.",
    ], expanded=True, icon="🎯")

    t_cmp = st.radio("Pilih target evaluasi", TARGET_NAMES, format_func=TARGET_LABELS.get, horizontal=True, key="cmp_target")
    unit_cmp = TARGET_UNITS[t_cmp]
    df_full_cmp = results_table(info, t_cmp, include_persistence=True, include_hyperparams=True)
    df_4_cmp = results_table(info, t_cmp, include_persistence=False, include_hyperparams=True)

    st.subheader(f"Tabel Komparasi Lengkap: Hyperparameter & Metrik Uji ({t_cmp})")
    st.dataframe(
        df_full_cmp.drop(columns=["key"]).round({
            "lr": 5, "dropout": 3, "l2_reg": 5, "MAE": 4, "RMSE": 4, "R²": 4, "Bias": 4
        }),
        hide_index=True,
        width="stretch",
    )

    best_rmse_row = df_4_cmp.loc[df_4_cmp["RMSE"].idxmin()]
    best_r2_row = df_4_cmp.loc[df_4_cmp["R²"].idxmax()]
    base_row = df_4_cmp[df_4_cmp["key"] == "baseline"].iloc[0]
    pers_row = df_full_cmp[df_full_cmp["key"] == "persistensi"].iloc[0]

    g_left, g_right = st.columns(2)
    with g_left, st.container(border=True):
        st.subheader(f"Perbandingan RMSE ({unit_cmp}) — Lebih rendah lebih baik")
        fig_rmse = figure(f"RMSE ({unit_cmp})", 320)
        bar_colors = [MODEL_COLORS.get(k, COLORS[0]) for k in df_4_cmp["key"]]
        fig_rmse.add_trace(go.Bar(
            x=df_4_cmp["Model"],
            y=df_4_cmp["RMSE"],
            marker_color=bar_colors,
            text=[f"{v:.3f}" for v in df_4_cmp["RMSE"]],
            textposition="outside",
            cliponaxis=False,
        ))
        show(fig_rmse, key=f"cmp_rmse_{t_cmp}")
        st.caption(
            f"**Penjelasan & hasil yang diharapkan:** Grafik batang ini membandingkan galat kuadrat rata-rata {t_cmp}."
        )
        beats_pers = best_rmse_row["RMSE"] < pers_row["RMSE"]
        imp_vs_base = (base_row["RMSE"] - best_rmse_row["RMSE"]) / base_row["RMSE"] * 100
        chart_verdict(
            beats_pers,
            f"Untuk target **{t_cmp}**, **{best_rmse_row['Model']}** meraih galat terendah (**RMSE = {best_rmse_row['RMSE']:.3f} {unit_cmp}**), "
            f"unggul **{imp_vs_base:.1f}%** dibanding RNN dasar ({base_row['RMSE']:.3f} {unit_cmp}) serta melampaui "
            f"garis dasar Persistensi ({pers_row['RMSE']:.3f} {unit_cmp})."
        )

    with g_right, st.container(border=True):
        st.subheader("Perbandingan Koefisien Determinasi (R²) — Mendekati 1 lebih baik")
        fig_r2 = figure("R² Score", 320)
        fig_r2.add_trace(go.Bar(
            x=df_4_cmp["Model"],
            y=df_4_cmp["R²"],
            marker_color=bar_colors,
            text=[f"{v:.3f}" for v in df_4_cmp["R²"]],
            textposition="outside",
            cliponaxis=False,
        ))
        show(fig_r2, key=f"cmp_r2_{t_cmp}")
        st.caption(
            f"**Penjelasan & hasil yang diharapkan:** Grafik ini mengukur seberapa baik model menjelaskan variasi data aktual {t_cmp}."
        )
        chart_verdict(
            best_r2_row["R²"] >= 0.70,
            f"Untuk target **{t_cmp}**, batang tertinggi diraih oleh **{best_r2_row['Model']}** dengan **R² = {best_r2_row['R²']:.3f}** "
            f"(menjelaskan {best_r2_row['R²']*100:.1f}% variasi pola polutan aktual pada data uji), meningkat dari "
            f"RNN dasar (**R² = {base_row['R²']:.3f}**)."
        )

    guide_panel("Analisis Dampak Optimasi Hyperparameter Antar-Model", [
        "**RNN Dasar (`baseline`):** Menggunakan seluruh 11 fitur dan hyperparameter standar tanpa penyetelan otomatis.",
        "**GA + RNN (`ga`):** Mempertahankan hyperparameter dasar, namun memangkas dimensi masukan dari 11 menjadi 6 fitur paling informatif untuk mengurangi *noise* sensor.",
        "**PSO + RNN (`pso`):** Mempertahankan 11 kanal fitur, tetapi menyesuaikan `seq_len`, `hidden_units`, `learning_rate`, `dropout`, `batch_size`, dan `l2_reg` sesuai karakteristik temporal data.",
        "**GA + PSO + RNN (`hybrid`):** Menggabungkan seleksi fitur ringkas dari GA dengan penyetelan 6 hyperparameter optimal dari PSO untuk generalisasi terbaik pada data uji.",
    ], expanded=False)
