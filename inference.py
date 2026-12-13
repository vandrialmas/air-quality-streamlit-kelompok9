"""Offline one-hour CO(GT) & NOx(GT) inference from saved checkpoints and 2-input Mamdani fuzzy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air_data import FEATURES, MIN_STEPS, SENSOR_FEATURES, TARGET_KEYS, TARGETS, make_windows, read_data, standardize
from fuzzy_system import compute_fuzzy_risk
from recurrent import predict

DEFAULT = Path(__file__).resolve().parent / "artifacts" / "uci-v2"
Z90 = 1.64485  # 90% symmetric prediction interval multiplier


def load_run(directory=DEFAULT):
    return json.loads((Path(directory) / "experiment.json").read_text(encoding="utf-8"))


def estimate(windows, weights, prep):
    return np.maximum(0.0, predict(windows, weights) * prep["y_std"] + prep["y_mean"])


def required_columns(result, model_key="hybrid"):
    cols = []
    for target in TARGETS:
        for c in result["targets"][target]["models"][model_key]["features"]:
            if c not in cols:
                cols.append(c)
    return cols


def required_length(result, model_key="hybrid"):
    return max(result["targets"][t]["models"][model_key]["params"]["length"] for t in TARGETS)


def forecast(source, directory=DEFAULT, model_key="hybrid"):
    directory = Path(directory)
    result = load_run(directory)
    cols = required_columns(result, model_key=model_key)
    max_len = required_length(result, model_key=model_key)

    frame = read_data(source, cols, require_contiguous=True)
    if len(frame) < max_len:
        raise ValueError(f"Diperlukan minimal {max_len} jam berurutan (tersedia {len(frame)}).")

    n_windows = len(frame) - max_len + 1
    timestamps = frame.index[max_len - 1:] + pd.Timedelta(hours=1)
    preds_by_target = {}
    ci_half_by_target = {}
    valid_by_target = {}

    for target in TARGETS:
        tkey = TARGET_KEYS[target]
        t_res = result["targets"][target]
        model = t_res["models"][model_key]
        prep = t_res["preprocessing"]
        length = int(model["params"]["length"])
        feats = model["features"]
        full_feats = prep["features"]
        indices = [full_feats.index(f) for f in feats]

        # Build aligned DataFrame with all preprocessing features (missing optional ones filled with median)
        aligned = pd.DataFrame(index=frame.index)
        for f in full_feats:
            aligned[f] = frame[f] if f in frame.columns else prep["median"][f]

        scaled = standardize(aligned, feats, prep)
        all_windows = make_windows(scaled, length)
        # Align windows to the last n_windows positions (ending at max_len-1 .. len(frame)-1)
        offset = max_len - length
        windows = all_windows[offset:offset + n_windows]

        # Check recent recency on sensor features (or selected features)
        check_cols = [c for c in feats if c in frame.columns]
        has_recent = frame[check_cols].notna().all(axis=1).to_numpy()
        valid_mask = np.array([
            has_recent[offset + i + length - MIN_STEPS: offset + i + length].sum() >= MIN_STEPS
            for i in range(n_windows)
        ], dtype=bool)

        with np.load(directory / f"{tkey}_{model_key}.npz", allow_pickle=False) as weights:
            yhat = estimate(windows, weights, prep)
        preds_by_target[target] = yhat
        val_rmse = float(model.get("val", {}).get("rmse", model["test"]["rmse"]))
        ci_half_by_target[target] = Z90 * val_rmse
        valid_by_target[target] = valid_mask

    rows = []
    co_half = ci_half_by_target["CO(GT)"]
    nox_half = ci_half_by_target["NOx(GT)"]
    for i in range(n_windows):
        ok = bool(valid_by_target["CO(GT)"][i] and valid_by_target["NOx(GT)"][i])
        if not ok:
            rows.append({
                "timestamp_target": timestamps[i],
                "CO_mg_m3": np.nan,
                "CO_low": np.nan,
                "CO_high": np.nan,
                "NOx_ppb": np.nan,
                "NOx_low": np.nan,
                "NOx_high": np.nan,
                "skor": np.nan,
                "prioritas": "Data kurang",
                "tindak_lanjut": f"Minimal {MIN_STEPS} jam terakhir harus memiliki pembacaan teramati.",
            })
        else:
            co_val = float(preds_by_target["CO(GT)"][i])
            nox_val = float(preds_by_target["NOx(GT)"][i])
            score, level, _icon, action = compute_fuzzy_risk(co_val, nox_val)
            rows.append({
                "timestamp_target": timestamps[i],
                "CO_mg_m3": co_val,
                "CO_low": max(0.0, co_val - co_half),
                "CO_high": co_val + co_half,
                "NOx_ppb": nox_val,
                "NOx_low": max(0.0, nox_val - nox_half),
                "NOx_high": nox_val + nox_half,
                "skor": score,
                "prioritas": level,
                "tindak_lanjut": action,
            })
    return pd.DataFrame(rows)
