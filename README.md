# Prakiraan CO satu jam ke depan

Proyek Kecerdasan Buatan TE2514031, Teknik Elektro ITK, kelas B, kelompok 9. Aplikasi memprakirakan konsentrasi karbon monoksida pada jam berikutnya dari riwayat respons sensor dan cuaca. Keluaran fuzzy menunjukkan prioritas verifikasi sensor pada skala internal proyek.

## Jalankan dashboard

Gunakan Python 3.12. Jalankan perintah berikut dari folder yang berisi app.py. Setelah dependensi terpasang, dashboard dan contoh prediksi dapat digunakan luring.

```sh
python -m venv .venv
# Linux atau macOS
source .venv/bin/activate
# Di Windows PowerShell, gunakan .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Pilih **Prediksi dan simulasi** lalu **Hitung prakiraan** untuk menggunakan enam baris contoh. Berkas yang sama ada di `artifacts/uci-v1/contoh_sensor.csv`. Untuk 5 Februari 2005 pukul 03.00, hasil contoh adalah 1,492 mg/m³, skor 24,24 dan prioritas Terpantau. CSV yang lebih panjang menghasilkan satu prediksi per jendela. Tanggal harus teratur setiap jam, tanpa zona waktu. Masukan −200 dan sel kosong menandai pembacaan hilang. Jika suatu kanal tidak memiliki pembacaan dalam empat jam terakhir, baris keluaran ditandai “Data kurang”.

Dashboard memakai grafik interaktif dengan zoom dan tooltip, statistik kelengkapan, filter tanggal pengujian, pilihan kurva model, diagnosis galat, serta unduhan CSV. Hasil prediksi manual tetap terlihat saat berpindah halaman; setelah masukan diedit, hasil perlu dihitung ulang. CSV kosong/rusak, header duplikat, waktu tidak valid dan nilai sensor tidak masuk akal ditolak dengan pesan yang menjelaskan perbaikannya. Respons sensor memakai satuan asli UCI; T dalam °C dan RH dalam persen.

Data yang ditampilkan adalah **data historis 10 Maret 2004–4 April 2005**, sebanyak 9.357 jam. CO teramati pada 7.674 jam; 1.683 jam (17,99%) tidak memiliki label CO. NMHC(GT) memiliki 90,23% nilai hilang dan tidak termasuk delapan kandidat fitur. Tidak ada angka acak yang ditampilkan sebagai pengukuran. Prioritas fuzzy 0–100 adalah skala internal proyek, bukan AQI, ISPU, atau penilaian risiko kesehatan.

## Eksperimen

Sumbernya [Air Quality, UCI, DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F). Arsip asli diambil sekali saat pelatihan. Kode memeriksa SHA-256 CSV, membaca pemisah titik koma dan koma desimal, serta mengabaikan baris dan kolom kosong. Eksplorasi harian yang ditampilkan aplikasi dan seluruh prediksi uji disimpan bersama checkpoint.

```sh
python train.py --out runs/eksperimen-1
python -m unittest -v test_pipeline test_dashboard
```

Pilih folder keluaran baru setiap kali mengulang pelatihan. Jika CSV resmi sudah tersedia, gunakan `python train.py --csv AirQualityUCI.csv --out runs/eksperimen-2`. Di dashboard, tab **Pelatihan ulang** juga mendukung CSV latih dengan delapan kandidat fitur dan CO(GT). Notebook mandiri `Forecasting_CO_Kelompok_9.ipynb` dapat dijalankan sel demi sel di Colab. Ia menyertakan kode eksperimen dan mengambil sendiri data UCI. Ketika melatih kembali, waktu komputasi dapat berbeda menurut perangkat dan jumlah thread BLAS.

Tabel memakai 1.302 target uji yang sama. MAE dan RMSE menggunakan mg/m³.

| Konfigurasi | Fitur | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| RNN dasar | 8 | 0,4721 | 0,6404 | 0,7419 |
| GA + RNN | 4 | 0,4569 | 0,6518 | 0,7326 |
| PSO + RNN | 8 | 0,4506 | 0,6326 | 0,7482 |
| GA + PSO + RNN | 4 | 0,4462 | 0,6363 | 0,7452 |
| Persistensi (CO terakhir) | 1 nilai CO | 0,5060 | 0,7764 | 0,6206 |

Hibrida memperoleh MAE terendah, sedangkan PSO + RNN memperoleh RMSE dan R² terbaik. Hasil ini berlaku untuk periode uji tersimpan; tidak menjamin kinerja yang sama pada lokasi atau sensor lain.

Split kronologis 70/15/15 berdasarkan jam target. Median dan standardisasi dipelajari pada bagian latih. Label CO hilang dikeluarkan. Fitur berakhir satu jam sebelum target. Untuk menyamakan waktu target pada semua konfigurasi, evaluasi mensyaratkan delapan jam riwayat dan sedikitnya satu pembacaan setiap kanal selama empat jam sebelum label. Seed GA/PSO 7, 19, 42. RNN pencarian memakai 1.024 jendela latih, lima epoch dan inisialisasi 271. RNN akhir memakai seluruh 4.957 jendela latih dengan inisialisasi 42. Empat model dibekukan memakai validasi sebelum evaluasi uji.

## Isi proyek

| Berkas | Fungsi |
|---|---|
| app.py, dashboard_ui.py | Delapan halaman Streamlit, grafik interaktif dan pelatihan ulang opsional per sesi |
| air_data.py | Pembacaan CSV UCI, data hilang, pembagian temporal dan standardisasi |
| optimize.py | GA turnamen, crossover, mutasi, elitisme, dan PSO dengan pbest/gbest |
| recurrent.py | RNN Elman, Adam, backpropagation through time dan checkpoint validasi |
| train.py | Empat eksperimen dan pembanding persistensi |
| inference.py, fuzzy_system.py | Inferensi bersama untuk input manual maupun CSV dan fuzzy Mamdani |
| artifacts/uci-v1/ | Empat bobot NPZ, preprocessing, riwayat semua kandidat, kurva, statistik dan prediksi |
| test_pipeline.py, test_dashboard.py | Verifikasi split, checkpoint dan metrik, fuzzy, navigasi, serta masukan manual/CSV |

Aplikasi memuat hanya bundle di `artifacts/uci-v1/` saat mulai. Nama `models/` pada riwayat repositori merujuk ke eksperimen terdahulu. Seluruh perhitungan regresi memakai RNN yang sama dalam pelatihan dan inferensi.

## Deploy ke Streamlit Community Cloud

Letakkan **isi** folder `Forecasting_CO` di akar [repositori kelompok](https://github.com/vandrialmas/air-quality-streamlit-kelompok9), sehingga `app.py`, `requirements.txt`, `.streamlit/config.toml`, dan `artifacts/uci-v1/` berada pada struktur yang sama seperti paket ini. Semua bobot NPZ dan CSV dalam `artifacts/uci-v1/` harus ikut diunggah. Folder `models/` lama tidak digunakan aplikasi ini dan dapat tetap berada di repo.

1. Buka [Streamlit Community Cloud](https://share.streamlit.io/), lalu pilih **Create app**.
2. Repository: `vandrialmas/air-quality-streamlit-kelompok9`.
3. Branch: `main` (atau cabang yang memuat perbaikan).
4. Main file path: `app.py`.
5. Pada **Advanced settings**, pilih Python **3.12**, lalu deploy. Tidak memerlukan secrets atau API key.

Jika aplikasi sudah terhubung ke repo dan cabang tersebut, pembaruan kode akan memicu pembaruan aplikasi. Pemilihan Python dilakukan pada pengaturan Cloud. Lihat [panduan deployment Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

Bundle model dimuat saat startup; dataset UCI asli hanya diunduh jika pengguna memilih pelatihan ulang tanpa CSV. Pelatihan ulang menggunakan CPU dan dapat memerlukan beberapa menit; gunakan mesin lokal untuk eksperimen panjang. Unggahan CSV dibatasi 10 MB.

## Verifikasi

Jalankan `python -m unittest -v test_pipeline test_dashboard`. Tujuh belas pengujian memeriksa reproduksi checkpoint, hitung ulang metrik, pembagian waktu, data hilang, format CSV, delapan halaman dashboard, persistensi hasil manual dan filter grafik. Tampilan dan prediksi contoh juga diperiksa pada server Streamlit lokal. Dependensi pada `requirements.txt` sesuai versi yang digunakan untuk pemeriksaan lokal (Python 3.14.2); target deployment yang disarankan adalah Python 3.12. Deployment di akun Cloud memerlukan koneksi pemilik repo.
