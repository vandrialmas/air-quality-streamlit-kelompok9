"""Interactive, offline-ready hourly CO forecasting dashboard for Kelompok 9."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from air_data import FEATURES, TARGET, official_csv, read_data
from dashboard_ui import COLORS, figure, heading, hero, history_chart, number, prediction_chart, show, styles
from fuzzy_system import ACTIONS, GRID, IN_CENTERS, LEVELS, OUT_CENTERS, fuzzy_detail, memberships
from inference import DEFAULT, forecast, load_run
from train import MODELS, run

st.set_page_config(page_title="CO Forecast · Kelompok 9", page_icon="🌿", layout="wide")
styles()
PAGES = ["Ringkasan", "Eksplorasi data", "Seleksi fitur GA", "Optimasi PSO", "Jaringan saraf",
         "Aturan fuzzy", "Prediksi dan simulasi", "Perbandingan model"]
directory = Path(st.session_state.get("active_run", DEFAULT))


@st.cache_data(show_spinner=False)
def read_bundle(path):
    root = Path(path)
    return (load_run(root), pd.read_csv(root / "test_predictions.csv", parse_dates=["timestamp_target"]),
            pd.read_csv(root / "daily.csv", parse_dates=["timestamp"]))


def results_table(result):
    rows = [{"Model": MODELS[key], "Fitur": len(model["features"]),
             "MAE": model["test"]["mae"], "RMSE": model["test"]["rmse"], "R²": model["test"]["r2"],
             "Bias": model["test"]["bias"]} for key, model in result["models"].items()]
    rows.append({"Model": "Persistensi (CO terakhir)", "Fitur": 1,
                 **{k: result["persistence"][v] for k, v in
                    [("MAE", "mae"), ("RMSE", "rmse"), ("R²", "r2"), ("Bias", "bias")]}})
    return pd.DataFrame(rows)


def preview_chart(key, hours=168):
    first = predictions.timestamp_target.min()
    data = predictions[predictions.timestamp_target < first + pd.Timedelta(hours=hours)]
    show(prediction_chart(data, [key], MODELS))


try:
    info, predictions, daily = read_bundle(str(directory))
except (OSError, ValueError, KeyError) as error:
    st.error(f"Artefak eksperimen tidak dapat dimuat. {error}")
    st.stop()

hybrid = info["models"]["hybrid"]
stats = info["data"]
summary = pd.DataFrame(stats["summary"]).set_index("variabel")
table = results_table(info)
is_original = directory.resolve() == DEFAULT.resolve()
source_name = "UCI Air Quality" if is_original else "Eksperimen sesi ini"
period = f"{pd.Timestamp(stats['from']):%d %b %Y} – {pd.Timestamp(stats['to']):%d %b %Y}"

st.sidebar.markdown('<div class="brand"><span class="brand-mark">CO</span><div><b>CO Forecast</b>'
                    '<br><small>Kelompok 9 · Teknik Elektro ITK</small></div></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed", key="navigation")
st.sidebar.divider()
st.sidebar.caption("SUMBER DATA AKTIF")
st.sidebar.write(source_name)
st.sidebar.caption(f"{period}\n\nData historis · Interval 1 jam\n\nHorizon prakiraan +1 jam · mg/m³")
if not is_original:
    if st.sidebar.button("Kembali ke eksperimen UCI"):
        st.session_state.pop("active_run", None)
        st.session_state.pop("manual_result", None)
        st.rerun()
st.sidebar.link_button("Repositori proyek ↗", "https://github.com/vandrialmas/air-quality-streamlit-kelompok9")

if page == PAGES[0]:
    hero("Prakiraan karbon monoksida", "Dari riwayat sensor menjadi prakiraan CO satu jam ke depan. "
         "Jelajahi data, bandingkan model, lalu coba prediksi dengan data Anda.",
         [source_name, period, "GA + PSO + RNN"])
    improvement = (1 - hybrid["test"]["mae"] / info["models"]["baseline"]["test"]["mae"]) * 100
    cols = st.columns(4)
    cols[0].metric("Jam dataset", f"{stats['rows']:,}", help="Seluruh jam dalam dataset historis.")
    cols[1].metric("CO tersedia", f"{summary.loc[TARGET, 'observed'] / stats['rows']:.1%}")
    cols[2].metric("MAE hibrida", f"{hybrid['test']['mae']:.3f}", f"-{improvement:.1f}%", delta_color="inverse",
                   help="mg/m³ pada periode uji. Persentase membandingkan MAE terhadap RNN dasar; lebih kecil lebih baik.")
    cols[3].metric("Fitur hibrida", f"{len(hybrid['features'])} / {len(FEATURES)}")
    left, right = st.columns([2.1, 1])
    with left, st.container(border=True):
        st.subheader("Aktual & prakiraan")
        st.caption("96 jam sejak awal periode uji · arahkan kursor untuk melihat nilai")
        preview_chart("hybrid", 96)
    with right, st.container(border=True):
        st.subheader("Hasil pengujian")
        st.caption(f"{len(predictions):,} target identik untuk seluruh model")
        best_mae = table.loc[table.MAE.idxmin()]
        best_rmse = table.loc[table.RMSE.idxmin()]
        st.write(f"**MAE terendah**  \n{best_mae.Model} · {best_mae.MAE:.3f} mg/m³")
        st.write(f"**RMSE terendah**  \n{best_rmse.Model} · {best_rmse.RMSE:.3f} mg/m³")
        st.caption("MAE mengukur galat rata-rata. RMSE lebih peka terhadap kesalahan besar.")
        st.button("Coba prakiraan →", on_click=lambda: st.session_state.update(navigation=PAGES[6]),
                  type="primary", width="stretch")
    st.subheader("Dari sensor ke keputusan pemantauan")
    st.markdown('<div class="flow"><div>01 · Riwayat sensor<small>Pengukuran berurutan per jam</small></div>'
                '<div>02 · GA + PSO<small>Pilih fitur dan hiperparameter</small></div>'
                '<div>03 · RNN<small>Prakiraan CO pada t + 1</small></div>'
                '<div>04 · Fuzzy<small>Prioritas verifikasi sensor</small></div></div>', unsafe_allow_html=True)
    st.caption("Fuzzy menggunakan skala internal proyek 0–100. Data di dashboard merupakan data historis, "
               "bukan pengukuran langsung kualitas udara saat ini.")

elif page == PAGES[1]:
    heading("Kenali data di balik prakiraan", "Statistik nilai teramati sebelum imputasi. Kode −200 dan sel kosong dihitung sebagai data hilang.")
    var = st.selectbox("Variabel", list(summary.index), index=list(summary.index).index(TARGET))
    item = summary.loc[var]
    a, b, c, d = st.columns(4)
    a.metric("Teramati", f"{int(item.observed):,}")
    b.metric("Data hilang", f"{item.missing / stats['rows']:.1%}")
    c.metric("Median", number(item['median'], 2))
    d.metric("Rentang nilai", f"{number(item['min'],1)} – {number(item['max'],1)}")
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
            fig.add_trace(go.Bar(x=(edges[:-1]+edges[1:])/2, y=item['hist'], width=np.diff(edges)*.94,
                                 marker_color=COLORS[0], name=var))
        fig.update_xaxes(title=var)
        show(fig)
    quality, split, custom = st.tabs(["Kelengkapan data", "Pembagian waktu", "Eksplorasi CSV"])
    with quality:
        missing = (summary.missing / stats['rows'] * 100).sort_values()
        fig = figure("", 390)
        fig.add_trace(go.Bar(x=missing, y=missing.index, orientation="h", marker_color=COLORS[1],
                             text=[f"{v:.1f}%" for v in missing], textposition="outside"))
        fig.update_xaxes(title="Data hilang (%)", range=[0, 110])
        show(fig)
        quality_table = summary[["observed", "missing", "min", "median", "max"]].copy()
        quality_table["hilang (%)"] = summary.missing / stats['rows'] * 100
        st.dataframe(quality_table.round(2), width="stretch")
        st.download_button("Unduh statistik data", quality_table.to_csv(), "kualitas_data.csv", "text/csv")
    with split:
        split_table = pd.DataFrame(stats["splits"]).T.rename(index={"train":"Latih · 70%", "val":"Validasi · 15%", "test":"Uji · 15%"},
                     columns={"from":"Mulai", "to":"Selesai", "hours":"Jam", "observed_target":"CO teramati", "n":"Target layak"})
        st.dataframe(split_table, width="stretch")
        st.caption("Urutan waktu dipertahankan. Median dan standardisasi dipelajari hanya dari data latih. "
                   "Label CO hilang dikeluarkan; semua fitur berakhir sebelum jam target.")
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
    heading("Seleksi fitur dengan GA", "Algoritma genetika mencari kombinasi kanal yang informatif dengan biaya fitur lebih rendah.")
    a, b, c = st.columns(3)
    a.metric("Kanal kandidat", len(FEATURES))
    b.metric("Kanal terpilih", len(hybrid['features']))
    c.metric("Seed pencarian", len(info['ga']))
    with st.container(border=True):
        st.subheader("Perkembangan fitness terbaik")
        show(history_chart(info['ga'], "Generasi", "Fitness (mg/m³)"))
    st.dataframe([{"Seed": g['seed'], "Fitness": g['fitness'], "Fitur": ", ".join(g['features']),
                   "Evaluasi": len(g['candidates']), "Pelatihan baru": g['new_fits']} for g in info['ga']],
                 hide_index=True, width="stretch")
    st.subheader("Kanal yang digunakan model hibrida")
    st.dataframe([{"Kanal": name, "Terpilih": name in hybrid['features']} for name in FEATURES],
                 hide_index=True, width="stretch")
    st.caption("Fitness = RMSE validasi + 0,03 × fitur aktif / 8; lebih kecil lebih baik. "
               "Enam individu, lima generasi, turnamen tiga individu, crossover 0,8, mutasi per bit 1/8, satu elit.")

elif page == PAGES[3]:
    heading("Optimasi hiperparameter dengan PSO", "Kawanan partikel mengeksplorasi panjang riwayat, unit RNN, learning rate, dan dropout.")
    choice = st.radio("Ruang fitur", ["Hasil GA", "Seluruh kanal"], horizontal=True)
    logs = info['pso_ga' if choice == 'Hasil GA' else 'pso_full']
    with st.container(border=True):
        st.subheader("Konvergensi pencarian")
        show(history_chart(logs, "Iterasi", "RMSE validasi terbaik (mg/m³)"))
    st.dataframe([{"Seed": g['seed'], **g['parameters'], "RMSE pencarian": g['fitness']} for g in logs],
                 hide_index=True, width="stretch")
    st.info("Riwayat 4, 6, atau 8 jam · 8–24 unit tersembunyi · learning rate 0,001–0,01 · dropout 0–0,25.")
    st.caption("Lima partikel, lima iterasi per seed. Inersia 0,65; koefisien percepatan 1,4. "
               "Fitness dihitung pada validasi, bukan periode uji.")

elif page == PAGES[4]:
    heading("Di dalam jaringan saraf", "RNN Elman mempelajari urutan sensor; checkpoint dipilih dari galat validasi.")
    key = st.selectbox("Model", list(MODELS), format_func=MODELS.get, index=3)
    model = info['models'][key]
    p = model['params']
    st.caption(f"{p['length']} jam × {len(model['features'])} kanal → {p['units']} unit tanh → CO t+1. "
               f"Learning rate {p['lr']} · dropout {p['dropout']} · checkpoint epoch {model['best_epoch']}.")
    for col, label, value in zip(st.columns(3), ["MAE uji (mg/m³)", "RMSE uji (mg/m³)", "R² uji"],
                                 [model['test']['mae'], model['test']['rmse'], model['test']['r2']]):
        col.metric(label, number(value))
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Kurva pembelajaran")
        h = pd.DataFrame(model['history'])
        fig = figure("MSE pada target baku")
        for col, label, color in [('train_mse_z', 'Latih', COLORS[0]), ('val_mse_z', 'Validasi', COLORS[2])]:
            fig.add_trace(go.Scatter(x=h.epoch, y=h[col], name=label, line=dict(color=color)))
        fig.add_vline(x=model['best_epoch'], line_dash="dot", line_color="#718192")
        fig.update_xaxes(title="Epoch")
        show(fig)
    with right, st.container(border=True):
        st.subheader("Aktual & prakiraan · 7 hari awal")
        preview_chart(key)

elif page == PAGES[5]:
    heading("Aturan fuzzy, secara transparan", "Lima aturan Mamdani mengubah CO menjadi prioritas verifikasi sensor pada skala internal proyek.")
    st.caption("Skor ini bukan AQI, ISPU, atau penilaian risiko kesehatan.")
    co = st.slider("CO untuk memeriksa aturan (mg/m³)", 0., 15., 3., .1)
    score, idx, deg, agg = fuzzy_detail(co)
    a, b = st.columns(2)
    a.metric("Skor pemantauan", f"{score:.2f} / 100")
    b.metric("Prioritas verifikasi", LEVELS[idx])
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Keanggotaan masukan")
        x = np.linspace(0, 15, 181)
        fig = figure("Derajat keanggotaan")
        for i, vals in enumerate(memberships(x, IN_CENTERS).T):
            fig.add_trace(go.Scatter(x=x, y=vals, name=LEVELS[i]))
        fig.add_vline(x=co, line_dash="dot")
        fig.update_xaxes(title="CO (mg/m³)")
        show(fig)
    with right, st.container(border=True):
        st.subheader("Agregasi & centroid")
        fig = figure("Derajat keanggotaan")
        for i, vals in enumerate(memberships(GRID, OUT_CENTERS).T):
            fig.add_trace(go.Scatter(x=GRID, y=vals, name=LEVELS[i], opacity=.4))
        fig.add_trace(go.Scatter(x=GRID, y=agg, name="Agregasi", fill="tozeroy", line=dict(color=COLORS[0])))
        fig.add_vline(x=score, line_dash="dot")
        fig.update_xaxes(title="Skor prioritas")
        show(fig)
    st.dataframe([{"Jika CO": label, "Maka prioritas": label, "Aktivasi": round(deg[i], 3),
                   "Tindak lanjut": ACTIONS[i]} for i, label in enumerate(LEVELS)], hide_index=True, width="stretch")
    st.info(ACTIONS[idx])

elif page == PAGES[6]:
    heading("Coba prakiraan satu jam ke depan", "Gunakan contoh sensor asli atau unggah riwayat Anda dengan format kolom yang sama.")
    length = hybrid['params']['length']
    st.caption(f"Minimal {length} jam berurutan · timestamp tanpa zona waktu, tepat pada jam penuh · "
               "−200 atau sel kosong untuk nilai hilang. Prioritas fuzzy memakai skala internal proyek.")
    manual, batch, training = st.tabs(["Input manual", "Unggah CSV", "Pelatihan ulang"])
    with manual:
        st.caption("Contoh di bawah berasal dari periode uji eksperimen aktif. Edit nilai lalu hitung ulang.")
        sample = pd.read_csv(directory / 'contoh_sensor.csv')
        edited = st.data_editor(sample, hide_index=True, width="stretch",
                                key=f"manual_{directory.name}_{info['source_sha256'][:10]}")
        signature = sha256((str(directory) + edited.to_csv(index=False)).encode()).hexdigest()
        if st.button("Hitung prakiraan", type="primary", key="predict_manual"):
            st.session_state.pop('manual_result', None)
            try:
                row = forecast(edited, directory).iloc[-1]
                st.session_state['manual_result'] = (signature, row)
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))
        saved = st.session_state.get('manual_result')
        if saved and saved[0] == signature:
            row = saved[1]
            if pd.isna(row.CO_mg_m3):
                st.warning(row.tindak_lanjut)
            else:
                a, b = st.columns(2)
                a.metric("CO (mg/m³)", f"{row.CO_mg_m3:.3f}")
                b.metric("Skor pemantauan", f"{row.skor:.2f} / 100")
                st.success(f"{row.timestamp_target} · {row.prioritas}. {row.tindak_lanjut}")
                st.caption("Waktu target = satu jam setelah pengukuran terakhir. "
                           "Hasil model merupakan estimasi berdasarkan pola data latih.")
        elif saved:
            st.info("Masukan berubah. Klik Hitung prakiraan untuk memperbarui hasil.")
    with batch:
        st.download_button("Unduh contoh CSV", (directory / 'contoh_sensor.csv').read_bytes(),
                           'contoh_sensor.csv', 'text/csv')
        csv = st.file_uploader("Riwayat per jam", type="csv")
        if csv is not None:
            try:
                out = forecast(BytesIO(csv.getvalue()), directory)
                a, b = st.columns(2)
                a.metric("Jendela prediksi", len(out))
                b.metric("Hasil tersedia", f"{out.CO_mg_m3.notna().sum()} / {len(out)}")
                st.dataframe(out, hide_index=True, width="stretch")
                if len(out) > 1:
                    st.line_chart(out.set_index('timestamp_target')[['CO_mg_m3']])
                st.download_button("Unduh hasil prediksi", out.to_csv(index=False), 'prakiraan_CO.csv', 'text/csv')
            except (ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))
    with training:
        st.write("Latih kembali keempat model dengan prosedur eksperimen yang sama. Hasil aktif hanya pada sesi ini.")
        st.caption("Pelatihan GA/PSO memakai CPU dan dapat memerlukan beberapa menit. "
                   "Data CSV harus memiliki delapan kandidat fitur dan CO(GT). Tanpa unggahan, data UCI resmi diunduh.")
        training_csv = st.file_uploader("Data latih alternatif (opsional)", type="csv")
        ready = st.checkbox("Saya siap menjalankan pelatihan", key="training_ready")
        if st.button("Latih empat model", disabled=not ready):
            try:
                with st.spinner("Melatih model dan memeriksa checkpoint..."):
                    raw = training_csv.getvalue() if training_csv else official_csv(Path('.cache') / 'AirQualityUCI.csv')
                    data = read_data(BytesIO(raw), [*FEATURES, TARGET])
                    temp = TemporaryDirectory(prefix='co-run-')
                    active = run(data, Path(temp.name) / 'session', sha256(raw).hexdigest())
                    st.session_state['run_temp'] = temp
                    st.session_state['active_run'] = str(active)
                    st.session_state.pop('manual_result', None)
                st.rerun()
            except (OSError, ValueError, TypeError, UnicodeError) as error:
                st.error(str(error))

else:
    heading("Bandingkan model dengan adil", f"{len(predictions):,} target uji identik. MAE dan RMSE dalam mg/m³; lebih kecil lebih baik. R² lebih besar lebih baik.")
    metric = st.radio("Metrik peringkat", ["MAE", "RMSE"], horizontal=True)
    ranked = table.sort_values(metric)
    left, right = st.columns([1.05, 1.5])
    with left, st.container(border=True):
        st.subheader(f"Peringkat berdasarkan {metric}")
        fig = figure("", 310)
        fig.add_trace(go.Bar(y=ranked.Model, x=ranked[metric], orientation="h",
                             marker_color=[COLORS[0]] + ["#b0c4ce"]*(len(ranked)-1),
                             text=[f"{v:.3f}" for v in ranked[metric]], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title=f"{metric} (mg/m³)", range=[0, ranked[metric].max()*1.3])
        show(fig)
    with right, st.container(border=True):
        st.subheader("Seluruh hasil uji")
        st.dataframe(table.round(4), hide_index=True, width="stretch")
        st.caption("Persistensi memakai CO teramati terakhir. Bias positif menunjukkan kecenderungan melebihkan nilai CO. "
                   "Peringkat ini untuk pelaporan uji; pemilihan checkpoint menggunakan validasi.")
    st.subheader("Telusuri periode pengujian")
    selected = st.multiselect("Kurva model", list(MODELS) + ['persistensi'], default=['hybrid'],
                             format_func=lambda k: MODELS.get(k, 'Persistensi'), key='compare_models')
    first, last = predictions.timestamp_target.min(), predictions.timestamp_target.max()
    dates = st.date_input("Periode grafik", value=(first.date(), min(first + pd.Timedelta(days=6), last).date()),
                          min_value=first.date(), max_value=last.date(), key='comparison_dates')
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        start, end = (pd.Timestamp(dates[0]), pd.Timestamp(dates[1]) + pd.Timedelta(days=1))
        subset = predictions[(predictions.timestamp_target >= start) & (predictions.timestamp_target < end)]
        if subset.empty:
            st.info("Tidak ada target uji yang memenuhi syarat pada periode ini. Pilih tanggal lain.")
        else:
            show(prediction_chart(subset, selected, MODELS))
            st.caption(f"{len(subset):,} target ditampilkan. Tabel dan peringkat di atas tetap menggunakan seluruh periode uji.")
    else:
        st.info("Pilih tanggal awal dan akhir untuk menampilkan grafik.")
    with st.expander("Diagnosis galat model"):
        key = st.selectbox("Model untuk diagnosis", list(MODELS), format_func=MODELS.get, index=3)
        a, b = st.columns(2)
        with a:
            fig = figure("Prediksi (mg/m³)")
            fig.add_trace(go.Scatter(x=predictions.aktual, y=predictions[key], mode='markers', name=MODELS[key],
                                    marker=dict(color=COLORS[0], opacity=.35, size=5)))
            top = max(predictions.aktual.max(), predictions[key].max())
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], name='Ideal', line=dict(color='#647484', dash='dot')))
            fig.update_xaxes(title='Aktual (mg/m³)')
            show(fig)
        with b:
            fig = figure('Jumlah target')
            fig.add_trace(go.Histogram(x=predictions[key]-predictions.aktual, marker_color=COLORS[1], nbinsx=35,
                                      name='Galat'))
            fig.add_vline(x=0, line_dash='dot')
            fig.update_xaxes(title='Prediksi − aktual (mg/m³)')
            show(fig)
    st.download_button("Unduh semua prediksi uji", (directory / 'test_predictions.csv').read_bytes(),
                       'prediksi_uji.csv', 'text/csv')
    st.download_button("Unduh metrik model", table.to_csv(index=False), 'metrik_model.csv', 'text/csv')

st.markdown('<div class="footnote">TE2514031 · Teknik Elektro ITK · Kelompok 9<br>'
            'Ariyo Arianto · Jhosua George Kamagi · Vandri Afli Navi Almas · Bernadt Jansen Rajagukguk</div>',
            unsafe_allow_html=True)
if is_original:
    st.caption("Sumber: [UCI Air Quality · DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F)")
