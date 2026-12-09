# Prakiraan CO satu jam ke depan

Proyek Kecerdasan Buatan TE2514031, Teknik Elektro ITK, kelas B, kelompok 9. Aplikasi memprakirakan konsentrasi karbon monoksida pada jam berikutnya dari riwayat respons sensor dan cuaca. Keluaran fuzzy menunjukkan prioritas verifikasi sensor pada skala internal proyek.

## Eksperimen

Sumbernya [Air Quality, UCI, DOI 10.24432/C59K5F](https://doi.org/10.24432/C59K5F). Arsip asli diambil sekali saat pelatihan. Kode memeriksa SHA-256 CSV, membaca pemisah titik koma dan koma desimal, serta mengabaikan baris dan kolom kosong. Eksplorasi harian yang ditampilkan aplikasi dan seluruh prediksi uji disimpan bersama checkpoint.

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
