"""Shared interface for the dashboard, notebook and command-line checks (CO & NOx)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from air_data import MIN_STEPS, SENSOR_FEATURES, TARGET_KEYS, TARGETS, make_windows, read_data, standardize
from fuzzy_system import compute_fuzzy_risk
from recurrent import predict

DEFAULT = Path(__file__).resolve().parent / "artifacts" / "uci-v2"


def load_run(directory=DEFAULT):
    directory = Path(directory)
    return json.loads((directory / "experiment.json").read_text(encoding="utf-8"))


def estimate(x, weights, prep):
    return np.maximum(0.0, predict(x, weights) * prep["y_std"] + prep["y_mean"])


def required_columns(result):
    cols = []
    for target in TARGETS:
        for c in result["targets"][target]["models"]["hybrid"]["features"]:
            if c not in cols:
                cols.append(c)
    return cols


def max_hybrid_length(result):
    return max(result["targets"][t]["models"]["hybrid"]["params"]["length"] for t in TARGETS)


def forecast(source, directory=DEFAULT):
    directory = Path(directory)
    result = load_run(directory)
    req_cols = required_columns(result)
    max_len = max_hybrid_length(result)
    frame = read_data(source, req_cols)
    if len(frame) < max_len:
        raise ValueError(f"Sediakan setidaknya {max_len} jam observasi.")

    dates = frame.index[max_len - 1:] + pd.Timedelta(hours=1)
    n_out = len(dates)
    preds = {}

    for target in TARGETS:
        tinfo = result["targets"][target]
        spec = tinfo["models"]["hybrid"]
        cols = spec["features"]
        length = int(spec["params"]["length"])
        tkey = TARGET_KEYS[target]
        inputs = make_windows(standardize(frame, cols, tinfo["preprocessing"]), length)
        # Align tail windows to the common output dates (offset if length < max_len)
        offset = max_len - length
        inputs = inputs[offset:]
        # Require per-channel evidence in the last four hours for sensor/weather features present in cols
        check_cols = [c for c in cols if c in SENSOR_FEATURES] or cols
        recent = make_windows(frame[check_cols].notna().to_numpy(), MIN_STEPS)[max_len - MIN_STEPS:]
        valid = recent.any(axis=1).all(axis=1)
        values = np.full(n_out, np.nan)
        if valid.any():
            with np.load(directory / f"{tkey}_hybrid.npz", allow_pickle=False) as weights:
                values[valid] = estimate(inputs[valid], weights, tinfo["preprocessing"])
        preds[target] = values

    rows = []
    for idx, date in enumerate(dates):
        co = preds["CO(GT)"][idx]
        nox = preds["NOx(GT)"][idx]
        if np.isfinite(co) and np.isfinite(nox):
            score, level, _, action = compute_fuzzy_risk(co, nox)
            rows.append((date, float(co), float(nox), score, level, action))
        else:
            rows.append((date, np.nan, np.nan, np.nan, "Data kurang", "Lengkapi riwayat sensor empat jam terakhir."))
    return pd.DataFrame(
        rows,
        columns=["timestamp_target", "CO_mg_m3", "NOx_ppb", "skor", "prioritas", "tindak_lanjut"],
    )
