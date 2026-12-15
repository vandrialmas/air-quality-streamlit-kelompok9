"""Offline one-hour CO(GT) & NOx(GT) inference matching Google Colab 2-layer ElmanMultiOutputRNN."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air_data import make_windows, read_data
from fuzzy_system import compute_fuzzy_risk

DEFAULT = Path(__file__).resolve().parent / "artifacts" / "colab-v1"
MODEL_KEYS = ("baseline", "ga", "pso", "hybrid")
Z90 = 1.645  # 90% symmetric prediction interval multiplier (matches Colab Cell 11)


def load_run(directory=DEFAULT):
    return json.loads((Path(directory) / "experiment.json").read_text(encoding="utf-8"))


def numpy_elman_2layer(x, w):
    """Pure-NumPy forward pass matching PyTorch ElmanMultiOutputRNN.eval()."""
    batch, seq_len, _ = x.shape
    h0 = np.zeros((batch, w["weight_hh_l0"].shape[0]), dtype=np.float32)
    h1 = np.zeros((batch, w["weight_hh_l1"].shape[0]), dtype=np.float32)
    w_ih0_T = w["weight_ih_l0"].T
    w_hh0_T = w["weight_hh_l0"].T
    b0 = w["bias_ih_l0"] + w["bias_hh_l0"]
    w_ih1_T = w["weight_ih_l1"].T
    w_hh1_T = w["weight_hh_l1"].T
    b1 = w["bias_ih_l1"] + w["bias_hh_l1"]
    for t in range(seq_len):
        xt = x[:, t, :]
        h0 = np.tanh(xt @ w_ih0_T + h0 @ w_hh0_T + b0)
        h1 = np.tanh(h0 @ w_ih1_T + h1 @ w_hh1_T + b1)
    return h1 @ w["fc_weight"].T + w["fc_bias"]


def _minmax_scale_x(frame, cols, scaler_x):
    all_feats = scaler_x["features"]
    scale = np.asarray(scaler_x["scale"], dtype=float)
    min_off = np.asarray(scaler_x["min"], dtype=float)
    dmin = np.asarray(scaler_x["data_min"], dtype=float)
    dmax = np.asarray(scaler_x["data_max"], dtype=float)
    ids = [all_feats.index(c) for c in cols]
    raw = frame[cols].to_numpy(dtype=float)
    # Fill any NaN in manual/uploaded input with midpoint of training min-max
    mid = 0.5 * (dmin[ids] + dmax[ids])
    filled = np.where(np.isnan(raw), mid, raw)
    return (filled * scale[ids] + min_off[ids]).astype(np.float32)


def _inverse_scale_y(y_norm, scaler_y):
    scale = np.asarray(scaler_y["scale"], dtype=float)
    min_off = np.asarray(scaler_y["min"], dtype=float)
    return (y_norm - min_off) / scale


def required_columns(result, model_key="hybrid"):
    return list(result["models"][model_key]["features"])


def required_length(result, model_key="hybrid"):
    return int(result["models"][model_key]["params"]["seq_len"])


def forecast(source, directory=DEFAULT, model_key="hybrid"):
    directory = Path(directory)
    result = load_run(directory)
    model = result["models"][model_key]
    feats = model["features"]
    seq_len = int(model["params"]["seq_len"])

    frame = read_data(source, feats, require_contiguous=True)
    if len(frame) < seq_len:
        raise ValueError(f"Diperlukan minimal {seq_len} jam berurutan (tersedia {len(frame)}).")

    scaled_x = _minmax_scale_x(frame, feats, result["scaler_X"])
    windows = make_windows(scaled_x, seq_len)
    timestamps = frame.index[seq_len - 1:] + pd.Timedelta(hours=1)

    with np.load(directory / f"{model_key}.npz", allow_pickle=False) as weights:
        preds_norm = numpy_elman_2layer(windows, weights)
    preds = _inverse_scale_y(preds_norm, result["scaler_y"])

    val_rmse_co = float(model["val_rmse"]["CO(GT)"])
    val_rmse_nox = float(model["val_rmse"]["NOx(GT)"])
    pi_co = Z90 * val_rmse_co
    pi_nox = Z90 * val_rmse_nox

    rows = []
    for i, ts in enumerate(timestamps):
        co_val = float(preds[i, 0])
        nox_val = float(preds[i, 1])
        score, level, _icon, action = compute_fuzzy_risk(max(0.0, co_val), max(0.0, nox_val))
        rows.append({
            "timestamp_target": ts,
            "CO_mg_m3": co_val,
            "CO_low": max(0.0, co_val - pi_co),
            "CO_high": co_val + pi_co,
            "NOx_ppb": nox_val,
            "NOx_low": max(0.0, nox_val - pi_nox),
            "NOx_high": nox_val + pi_nox,
            "skor": score,
            "prioritas": level,
            "tindak_lanjut": action,
        })
    return pd.DataFrame(rows)


def forecast_four_models(source, directory=DEFAULT, model_labels=None):
    labels = model_labels or {}
    records = []
    for mk in MODEL_KEYS:
        try:
            row = forecast(source, directory=directory, model_key=mk).iloc[-1]
            records.append({
                "key": mk,
                "Model": labels.get(mk, mk),
                "timestamp_target": row.timestamp_target,
                "CO(GT) (mg/m³)": float(row.CO_mg_m3),
                "PI 90% CO": f"{row.CO_low:.2f} – {row.CO_high:.2f}",
                "NOx(GT) (ppb)": float(row.NOx_ppb),
                "PI 90% NOx": f"{row.NOx_low:.0f} – {row.NOx_high:.0f}",
                "Skor Fuzzy (/100)": float(row.skor),
                "Prioritas": row.prioritas,
                "Tindak lanjut": row.tindak_lanjut,
            })
        except (ValueError, KeyError, OSError):
            continue
    return pd.DataFrame(records)
