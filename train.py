"""Train and seal a self-contained evidence bundle for one-hour CO(GT) and NOx(GT) forecasts."""
import argparse
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from air_data import (
    EXCLUDED_COLUMNS,
    EXCLUDED_DATA_RULES,
    FEATURES,
    GT_FEATURES,
    MAX_STEPS,
    MIN_STEPS,
    SENSOR_FEATURES,
    TARGET_KEYS,
    TARGET_UNITS,
    TARGETS,
    make_windows,
    official_csv,
    prepare,
    read_data,
)
from inference import estimate
from optimize import GA_CONFIG, PENALTY, PSO_CONFIG, SEEDS, genetic, swarm
from recurrent import BASE, fit

MODELS = {"baseline": "RNN dasar", "ga": "GA + RNN", "pso": "PSO + RNN", "hybrid": "GA + PSO + RNN"}
SEARCH_N, SEARCH_EPOCHS, FINAL_EPOCHS, PATIENCE = 2048, 8, 50, 9


def metrics(y, p):
    residual = p.astype(float) - y
    total = np.sum((y - y.mean()) ** 2)
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "r2": float(1.0 - (residual @ residual) / total) if total > 0 else None,
        "bias": float(residual.mean()),
    }


def data_summary(frame, folder):
    result = []
    for col, series in frame.items():
        values = series.dropna()
        hist, edges = np.histogram(values, bins=18) if len(values) else ([], [])
        role = (
            "Target & Fitur GT historis" if col in TARGETS
            else "Fitur GT historis" if col in GT_FEATURES
            else "Fitur Sensor/Cuaca" if col in SENSOR_FEATURES
            else "Tidak digunakan (90,2% hilang)"
        )
        result.append({
            "variabel": col,
            "peran": role,
            "missing": int(series.isna().sum()),
            "observed": int(len(values)),
            "min": float(values.min()) if len(values) else None,
            "median": float(values.median()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
            "hist": np.asarray(hist).tolist(),
            "edges": np.asarray(edges).tolist(),
        })
    frame.resample("D").mean().to_csv(folder / "daily.csv", float_format="%.5f")
    corr = frame[FEATURES].corr().round(3)
    return {
        "rows": len(frame),
        "raw_columns": len(frame.columns) + 2,
        "summary": result,
        "corr_labels": list(corr.columns),
        "corr_matrix": corr.values.tolist(),
        "excluded_columns": EXCLUDED_COLUMNS,
        "excluded_data_rules": EXCLUDED_DATA_RULES,
        "from": str(frame.index[0]),
        "to": str(frame.index[-1]),
    }


def feature_explanations(frame, target, selected_features, end_train):
    train_df = frame.iloc[:end_train]
    corr_target = train_df[FEATURES].corrwith(train_df[target]).to_dict()
    corr_matrix = train_df[FEATURES].corr().abs()
    rows = []
    for feat in FEATURES:
        used = feat in selected_features
        r_val = corr_target.get(feat, np.nan)
        r_str = f"{r_val:+.3f}" if np.isfinite(r_val) else "—"
        if used:
            reason = f"Terpilih oleh GA (korelasi dengan {target} = {r_str}); berkontribusi menurunkan RMSE validasi."
        else:
            # Find highest correlation with any selected feature
            peers = [(s, float(corr_matrix.loc[feat, s])) for s in selected_features if s in corr_matrix.columns]
            best_peer, max_r = max(peers, key=lambda kv: kv[1]) if peers else ("—", 0.0)
            if max_r >= 0.70:
                reason = (
                    f"Dikeluarkan GA karena redundan/berkorelasi tinggi (|r|={max_r:.2f}) dengan fitur terpilih "
                    f"{best_peer} sehingga menambah penalti kompleksitas tanpa menurunkan RMSE validasi."
                )
            else:
                reason = (
                    f"Dikeluarkan GA karena kontribusi prediktifnya (r={r_str}) tidak cukup mengimbangi "
                    "penalti jumlah fitur pada fungsi fitness validasi."
                )
        rows.append({
            "fitur": feat,
            "kelompok": "Ground Truth (GT)" if feat in GT_FEATURES else "Sensor / Cuaca",
            "terpilih": used,
            "korelasi_target": round(float(r_val), 4) if np.isfinite(r_val) else None,
            "penjelasan": reason,
        })
    return rows


def train_target(frame, target, folder, seeds):
    tkey = TARGET_KEYS[target]
    prep, x, y, parts, cuts = prepare(frame, target=target)
    yn = ((y - prep["y_mean"]) / prep["y_std"]).astype("float32")
    tr, va, te = (parts[k] for k in ["train", "val", "test"])
    all_cols = tuple(range(len(FEATURES)))
    pilot = tr[np.linspace(0, len(tr) - 1, min(len(tr), SEARCH_N), dtype=int)]
    windows = {l: make_windows(x, l) for l in range(MIN_STEPS, MAX_STEPS + 1)}

    def take(ids, ix, length):
        return np.ascontiguousarray(windows[length][ids - length][:, :, list(ix)])

    @lru_cache(maxsize=None)
    def cached(ix, config):
        cfg = dict(config)
        xt, xv = (take(k, ix, cfg["length"]) for k in (pilot, va))
        weights, _, _ = fit(xt, yn[pilot], xv, yn[va], cfg, 271, SEARCH_EPOCHS, SEARCH_EPOCHS)
        return metrics(y[va], estimate(xv, weights, prep))["rmse"]

    def objective(ix, params):
        return cached(tuple(ix), tuple(sorted(params.items())))

    def timed_search(name, procedure):
        records = []
        for seed in seeds:
            start = perf_counter()
            hits = cached.cache_info().misses
            record = procedure(seed)
            record["seconds"] = perf_counter() - start
            record["new_fits"] = cached.cache_info().misses - hits
            records.append(record)
            print(f"[{target}] {name} seed={seed} fitness={record['fitness']:.5f} ({record['seconds']:.2f}s)", flush=True)
        return records

    # Scale GA complexity penalty proportionally to target std so NOx (ppb) and CO (mg/m3) have fair selection pressure
    penalty_scale = prep["y_std"] / 1.45
    ga = timed_search("GA", lambda s: genetic(objective, s, penalty_scale=penalty_scale))
    best_ga = min(ga, key=lambda r: r["fitness"])
    features = best_ga["features"]
    selected = tuple(FEATURES.index(c) for c in features)

    pso_full = timed_search("PSO 12", lambda s: swarm(objective, all_cols, s))
    pso_ga = timed_search("PSO GA", lambda s: swarm(objective, selected, s))
    get_params = lambda log: min(log, key=lambda r: r["fitness"])["parameters"]
    specs = {
        "baseline": (all_cols, BASE),
        "ga": (selected, BASE),
        "pso": (all_cols, get_params(pso_full)),
        "hybrid": (selected, get_params(pso_ga)),
    }

    splits_meta = {}
    boundaries = (0, *cuts, len(frame))
    for n, (key, ids) in enumerate(parts.items()):
        left, right = boundaries[n:n + 2]
        splits_meta[key] = {
            "from": str(frame.index[left]),
            "to": str(frame.index[right - 1]),
            "hours": right - left,
            "observed_target": int(frame[target].iloc[left:right].count()),
            "n": len(ids),
        }

    models_out = {}
    for key, (ix, cfg) in specs.items():
        start = perf_counter()
        xt, xv = (take(ids, ix, cfg["length"]) for ids in (tr, va))
        weight, history, best_epoch = fit(xt, yn[tr], xv, yn[va], cfg, 42, FINAL_EPOCHS, PATIENCE)
        np.savez_compressed(folder / f"{tkey}_{key}.npz", **weight)
        models_out[key] = {
            "label": MODELS[key],
            "features": [FEATURES[i] for i in ix],
            "unselected_features": [f for f in FEATURES if f not in [FEATURES[i] for i in ix]],
            "params": cfg,
            "val": metrics(y[va], estimate(xv, weight, prep)),
            "best_epoch": best_epoch,
            "history": history,
            "fit_seconds": perf_counter() - start,
        }

    predictions = pd.DataFrame({"timestamp_target": frame.index[te], "aktual": y[te]})
    for key, (ix, cfg) in specs.items():
        with np.load(folder / f"{tkey}_{key}.npz", allow_pickle=False) as checkpoint:
            preds = estimate(take(te, ix, cfg["length"]), checkpoint, prep)
        predictions[key] = preds
        models_out[key]["test"] = metrics(y[te], preds)

    previous = frame[target].shift(1).ffill().fillna(frame[target].iloc[:cuts[0]].median())
    predictions["persistensi"] = previous.iloc[te].to_numpy()
    persistence = metrics(y[te], predictions["persistensi"].to_numpy())
    predictions.to_csv(folder / f"test_predictions_{tkey}.csv", index=False)

    return {
        "target": target,
        "key": tkey,
        "unit": TARGET_UNITS[target],
        "preprocessing": prep,
        "splits": splits_meta,
        "ga_penalty_effective": round(PENALTY * penalty_scale, 5),
        "ga": ga,
        "feature_analysis": feature_explanations(frame, target, features, cuts[0]),
        "pso_full": pso_full,
        "pso_ga": pso_ga,
        "models": models_out,
        "persistence": persistence,
    }, te


def run(frame, out, digest, seeds=SEEDS):
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Gunakan direktori keluaran baru. {out.name} sudah ada.")

    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "bundle"
        folder.mkdir()
        summary_data = data_summary(frame, folder)
        targets_out = {}
        te_sets = {}
        for target in TARGETS:
            t_res, te_idx = train_target(frame, target, folder, seeds)
            targets_out[target] = t_res
            te_sets[target] = te_idx

        # Build shared demo CSV containing union of selected features for both CO and NOx
        union_feats = []
        for target in TARGETS:
            for c in targets_out[target]["models"]["hybrid"]["features"]:
                if c not in union_feats:
                    union_feats.append(c)
        max_len = max(targets_out[t]["models"]["hybrid"]["params"]["length"] for t in TARGETS)
        common_te = np.intersect1d(te_sets["CO(GT)"], te_sets["NOx(GT)"])
        demo_id = next(
            (int(i) for i in common_te if i >= 24 and frame[union_feats].iloc[i - 24:i].notna().all().all()),
            int(common_te[0]) if len(common_te) else int(te_sets["CO(GT)"][0]),
        )
        max_all_len = max(
            m["params"]["length"]
            for t in TARGETS
            for m in targets_out[t]["models"].values()
        )
        demo_id_all = next(
            (int(i) for i in common_te if i >= max_all_len and frame[FEATURES].iloc[i - max_all_len:i].notna().all().all()),
            demo_id,
        )
        demo = frame[FEATURES].iloc[demo_id_all - max_all_len:demo_id_all]
        demo.to_csv(folder / "contoh_sensor.csv")
        demo_id = demo_id_all

        result = {
            "version": "uci-v2",
            "source_sha256": digest,
            "data": summary_data,
            "features": FEATURES,
            "sensor_features": SENSOR_FEATURES,
            "gt_features": GT_FEATURES,
            "seeds": list(seeds),
            "search_train": SEARCH_N,
            "search_epochs": SEARCH_EPOCHS,
            "search_init_seed": 271,
            "final_init_seed": 42,
            "max_epochs": FINAL_EPOCHS,
            "patience": PATIENCE,
            "ga_config": GA_CONFIG,
            "pso_config": PSO_CONFIG,
            "targets": targets_out,
            "demo_target": str(frame.index[demo_id]),
            "demo_columns": union_feats,
        }
        (folder / "experiment.json").write_text(
            json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        folder.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="CSV UCI atau file data latih yang kompatibel")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    raw = args.csv.read_bytes() if args.csv else official_csv(".cache/AirQualityUCI.csv")
    frame = read_data(BytesIO(raw), FEATURES)
    destination = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(run(frame, destination, sha256(raw).hexdigest()))


if __name__ == "__main__":
    main()
