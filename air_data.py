"""Hourly UCI observations, chronological partitions and train-only transforms for CO(GT) & NOx(GT)."""
from hashlib import sha256
import csv
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
UCI_CSV_SHA256 = "13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996"
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

TARGET = "CO(GT)"
TARGETS = ["CO(GT)", "NOx(GT)"]
TARGET_KEYS = {"CO(GT)": "co", "NOx(GT)": "nox"}
TARGET_UNITS = {"CO(GT)": "mg/m³", "NOx(GT)": "ppb"}

SENSOR_FEATURES = [
    "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH", "AH",
]
GT_FEATURES = ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]
FEATURES = SENSOR_FEATURES + GT_FEATURES
NON_NEGATIVE_COLS = [c for c in FEATURES if c != "T"] + ["NMHC(GT)"]

EXCLUDED_COLUMNS = [
    {
        "kolom": "NMHC(GT)",
        "kategori": "Ground Truth (dikeluarkan)",
        "hilang_persen": 90.2,
        "alasan": "8.443 dari 9.357 jam bernilai hilang (-200); sensor referensi NMHC berhenti merekam setelah awal periode sehingga tidak valid diimputasi.",
    },
    {
        "kolom": "Date, Time",
        "kategori": "Metadata waktu",
        "hilang_persen": 0.0,
        "alasan": "Digabung menjadi indeks kronologis 'timestamp' untuk menjaga urutan jam dan pemisahan latih/validasi/uji, bukan fitur numerik mentah.",
    },
    {
        "kolom": "2 kolom kosong ujung CSV",
        "kategori": "Artefak format CSV UCI",
        "hilang_persen": 100.0,
        "alasan": "Dua pemisah titik koma kosong di akhir tiap baris CSV asli UCI tanpa nama header dan tanpa data.",
    },
]

EXCLUDED_DATA_RULES = [
    {
        "aturan": "Nilai sentinel -200",
        "perlakuan": "Diubah menjadi NaN (data hilang). Pada fitur input diisi median partisi latih; pada target tidak pernah diimputasi.",
    },
    {
        "aturan": "Jam dengan target CO(GT) atau NOx(GT) hilang",
        "perlakuan": "Dikeluarkan dari himpunan sampel evaluabel (1.683 jam untuk CO(GT), 1.639 jam untuk NOx(GT)), namun baris waktu tetap dipertahankan agar jarak antar-jam tidak merapat.",
    },
    {
        "aturan": "Jendela riwayat tanpa observasi pada 4 jam terakhir",
        "perlakuan": "Ditolak pada pelatihan dan ditandai 'Data kurang' saat inferensi agar prediksi tidak bergantung penuh pada angka imputasi.",
    },
]

MIN_STEPS, MAX_STEPS = 4, 8


def official_csv(cache):
    path = Path(cache)
    if path.exists():
        raw = path.read_bytes()
    else:
        req = Request(UCI_URL, headers={"User-Agent": USER_AGENT})
        with urlopen(req, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
            raw = archive.read("AirQualityUCI.csv")
        if sha256(raw).hexdigest() == UCI_CSV_SHA256:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    if sha256(raw).hexdigest() != UCI_CSV_SHA256:
        raise ValueError("Berkas cache berbeda dari CSV UCI untuk eksperimen ini.")
    return raw


def numbers(series):
    text = series.astype("string").str.strip().replace("", pd.NA).str.replace(",", ".", regex=False)
    values = pd.to_numeric(text, errors="coerce").astype(float)
    if (text.notna() & values.isna()).any() or np.isinf(values).any():
        raise ValueError(f"Kolom {series.name} berisi angka yang tidak valid.")
    values = values.replace(-200, np.nan)
    name = series.name
    if name in NON_NEGATIVE_COLS and (values < 0).any():
        raise ValueError(f"Kolom {name} tidak boleh negatif; gunakan -200 atau sel kosong untuk data hilang.")
    if name == "RH" and (values > 100).any():
        raise ValueError("Kelembapan relatif RH harus berada pada rentang 0–100%.")
    if name == "T" and (values < -273.15).any():
        raise ValueError("Suhu T dalam °C tidak boleh lebih rendah dari nol mutlak (-273,15).")
    return values


def read_data(file, required, require_contiguous=True):
    """Accept the original UCI CSV or an ISO timestamp CSV, including forecast-only inputs."""
    if isinstance(file, pd.DataFrame):
        data = file.copy()
    else:
        try:
            raw = pd.read_csv(file, sep=None, engine="python", header=None,
                              dtype=str, encoding="utf-8-sig")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as error:
            raise ValueError("CSV kosong atau format pemisah/barisnya tidak valid.") from error
        if raw.empty:
            raise ValueError("CSV tidak memuat baris observasi.")
        data = raw.iloc[1:].copy()
        data.columns = raw.iloc[0].fillna("").tolist()
    data = data.dropna(how="all").copy()
    if not all(isinstance(name, str) for name in data.columns):
        raise ValueError("Nama kolom harus berupa teks.")
    data.columns = data.columns.str.strip().str.lstrip("\ufeff")
    unnamed = (data.columns == "") | data.columns.str.startswith("Unnamed:")
    if data.loc[:, unnamed].notna().any().any():
        raise ValueError("Ada kolom berisi nilai tanpa nama header. Lengkapi nama kolom CSV.")
    data = data.loc[:, ~unnamed]
    if data.empty:
        raise ValueError("CSV tidak memuat baris observasi.")
    if data.columns.duplicated().any():
        raise ValueError("Nama kolom harus unik.")
    if {"Date", "Time"} <= set(data.columns):
        dates = data.pop("Date").astype(str).str.strip() + " " + data.pop("Time").astype(str).str.strip()
        times = pd.to_datetime(dates, format="%d/%m/%Y %H.%M.%S", errors="coerce")
    else:
        key = next((k for k in ["timestamp", "Date_Time"] if k in data), None)
        if key is None:
            raise ValueError("Sertakan timestamp ISO, atau pasangan Date dan Time seperti pada CSV UCI.")
        timestamps = data.pop(key).astype("string").str.strip()
        if timestamps.str.contains(r"(?:[zZ]|[+-]\d{2}:?\d{2})$", regex=True, na=False).any():
            raise ValueError("Gunakan timestamp ISO waktu lokal tanpa zona waktu, misalnya 2005-02-05 02:00:00.")
        try:
            times = pd.to_datetime(timestamps, format="ISO8601", errors="coerce")
        except (ValueError, TypeError) as error:
            raise ValueError("Gunakan timestamp ISO waktu lokal tanpa zona waktu, misalnya 2005-02-05 02:00:00.") from error
    if isinstance(times.dtype, pd.DatetimeTZDtype) or not pd.api.types.is_datetime64_dtype(times.dtype):
        raise ValueError("Gunakan timestamp ISO waktu lokal tanpa zona waktu, misalnya 2005-02-05 02:00:00.")
    if times.isna().any() or times.duplicated().any():
        raise ValueError("Ada waktu kosong, tidak valid, atau duplikat.")
    if not times.dt.floor("h").equals(times):
        raise ValueError("Setiap waktu observasi harus tepat pada jam penuh.")
    absent = [name for name in required if name not in data]
    if absent:
        raise ValueError("Kolom wajib belum ada: " + ", ".join(absent))
    values = data.apply(numbers)
    values.index = pd.DatetimeIndex(times, name="timestamp")
    values = values.sort_index()
    if require_contiguous and not values.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Riwayat harus berurutan per jam. Isi jam yang hilang sebagai baris kosong beserta timestamp.")
    return values


def fit_transform(frame, end_train, target=TARGET):
    training = frame.iloc[:end_train]
    x = training[FEATURES]
    med = x.median()
    if med.isna().any() or training[target].dropna().empty:
        raise ValueError(f"Data latih tidak cukup untuk menghitung parameter {target}.")
    filled = x.fillna(med)
    y = training[target].dropna()
    return {
        "target": target,
        "features": FEATURES,
        "median": med.tolist(),
        "mean": filled.mean().tolist(),
        "std": filled.std(ddof=0).replace(0, 1).tolist(),
        "y_mean": float(y.mean()),
        "y_std": float(y.std(ddof=0)) or 1.0,
    }


def standardize(frame, columns, prep):
    ids = [prep["features"].index(c) for c in columns]
    raw = frame[columns].to_numpy(dtype=float)
    filled = np.where(np.isnan(raw), np.asarray(prep["median"])[ids], raw)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = ((filled - np.asarray(prep["mean"])[ids]) / np.asarray(prep["std"])[ids]).astype("float32")
    if not np.isfinite(scaled).all():
        raise ValueError("Nilai sensor terlalu besar untuk dihitung. Periksa angka dan satuan masukan.")
    return scaled


def make_windows(arr, length):
    return np.lib.stride_tricks.sliding_window_view(arr, length, axis=0).swapaxes(1, 2)


def prepare(frame, target=TARGET):
    n = len(frame)
    if n < MAX_STEPS + 6:
        raise ValueError("Data latih terlalu pendek untuk membentuk jendela dan tiga partisi kronologis.")
    a, b = int(n * 0.70), int(n * 0.85)
    prep = fit_transform(frame, a, target=target)
    x = standardize(frame, FEATURES, prep)
    y = frame[target].to_numpy(dtype=float)
    # A target at i only sees inputs through i-1 (causally available before t+1).
    anchors = np.arange(MAX_STEPS, n)
    # Require recent sensor/weather readings in the last MIN_STEPS hours.
    present = make_windows(frame[SENSOR_FEATURES].notna().to_numpy(), MIN_STEPS)
    usable = present[anchors - MIN_STEPS].any(axis=1).all(axis=1)
    anchors = anchors[usable & np.isfinite(y[anchors])]
    splits = {
        "train": anchors[anchors < a],
        "val": anchors[(anchors >= a) & (anchors < b)],
        "test": anchors[anchors >= b],
    }
    if any(len(part) < 2 for part in splits.values()):
        raise ValueError(f"Setiap partisi memerlukan sedikitnya dua target {target} dengan riwayat sensor.")
    return prep, x, y, splits, (a, b)
