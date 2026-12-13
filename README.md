# Prakiraan Kualitas Udara CO(GT) & NOx(GT) — Kelompok 9 (Revisi v2 + Dual Theme)

Aplikasi dan eksperimen proyek mata kuliah **Kecerdasan Buatan (TE2514031)** Teknik Elektro Institut Teknologi Kalimantan (ITK), Kelompok 9 Kelas B:
- Ariyo Arianto (04231013)
- Jhosua George Kamagi (04231043)
- Vandri Afli Navi Almas (04231089)
- Bernadt Jansen Rajagukguk (04221062)

## Pembaruan Utama (Sesuai 8 Catatan Revisi Dosen & UI Interaktif)
1. **Grafik NOx setelah forecasting**: Halaman *Prediksi dan simulasi* menampilkan grafik riwayat + hasil prakiraan (+ PI 90%) untuk **CO(GT)** dan **NOx(GT)** secara bersamaan (mode manual, simulasi *What-If*, dan unggah CSV).
2. **Forecasting multi-target `CO(GT)` dan `NOx(GT)`**: Pipeline *Residual Elman RNN* (+ *Cosine Annealing LR*) melatih dan mengevaluasi 4 model terpisah untuk `CO(GT)` (mg/m³) dan `NOx(GT)` (ppb) pada horizon +1 jam.
3. **6 Hiperparameter PSO**: PSO mengoptimasi `length`, `units`, `lr`, `dropout`, `batch_size`, dan `l2`, lengkap dengan tabel parameter internal PSO (`particles=6`, `iterations=6`, `w=0.65`, `c1=1.40`, `c2=1.40`, `v_max=0.35`, `seeds=[7, 19, 42]`) dan inspeksi lintasan partikel interaktif.
4. **Penjelasan fitur yang tidak digunakan**: Halaman *Seleksi fitur GA* menampilkan tabel eksplisit fitur terpilih vs fitur tidak digunakan beserta korelasi/alasan redundansi serta penjelajah kromosom GA per generasi.
5. **Ground Truth historis dimasukkan**: 12 kandidat fitur terdiri dari 8 sensor/cuaca + 4 Ground Truth historis (`CO(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`) pada jendela `t-L…t-1` (tanpa data leakage).
6. **Penjelasan data yang tidak dipakai**: Halaman *Eksplorasi data* menjelaskan pengeluaran `NMHC(GT)` (90,2% hilang), `Date`/`Time`, 2 kolom kosong ujung CSV UCI, sentinel `-200`, target hilang, dan jendela `<4` jam.
7. **Fuzzy Mamdani 2-Input (CO + NOx)**: 2 input (`CO(GT)` + `NOx(GT)`), 25 aturan (matriks 5×5), agregasi `max`, defuzzifikasi centroid (skor 0–100), skenario cepat, serta permukaan keputusan 2D & 3D interaktif.
8. **Perbandingan lengkap 4 model & Mode Terang/Gelap**: Evaluasi adil `RNN dasar`, `GA + RNN`, `PSO + RNN`, dan `GA + PSO + RNN` (+ toggle `Persistensi`), simulasi *What-If* sensor real-time, serta tombol **Mode Gelap / Mode Terang** di bagian atas halaman.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Melatih Ulang & Pengujian
```bash
python3 train.py --out artifacts/uci-v2
python3 -m unittest discover -p "test_*.py" -v
```
