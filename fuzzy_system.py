"""Two-input 5-level Mamdani Fuzzy Inference System matching Google Colab Cell 9."""
import numpy as np

LEVELS = ["Rendah", "Terpantau", "Meningkat", "Tinggi", "Sangat tinggi"]
ICONS = ["🟢", "🟡", "🟠", "🔴", "🟣"]
ACTIONS = [
    "Catat hasil pemantauan rutin untuk CO dan NOx.",
    "Amati tren CO dan NOx pada jam berikutnya.",
    "Bandingkan pembacaan sensor CO/NOx dengan alat referensi.",
    "Prioritaskan verifikasi pengukuran dan cek potensi lonjakan polutan.",
    "Segera periksa sensor, ulangi pengukuran referensi CO dan NOx, dan beri peringatan dini.",
]

GRID = np.linspace(0.0, 100.0, 400)


def co_memberships(co_val):
    v = np.asarray(co_val, dtype=float)
    return np.stack([
        np.clip((2.0 - v) / 2.0, 0.0, 1.0),
        np.clip(np.minimum((v - 0.5) / 2.0, (4.5 - v) / 2.0), 0.0, 1.0),
        np.clip(np.minimum((v - 2.5) / 2.0, (7.0 - v) / 2.5), 0.0, 1.0),
        np.clip(np.minimum((v - 4.5) / 2.5, (10.0 - v) / 3.0), 0.0, 1.0),
        np.clip((v - 7.5) / 3.0, 0.0, 1.0),
    ], axis=-1)


def nox_memberships(nox_val):
    v = np.asarray(nox_val, dtype=float)
    return np.stack([
        np.clip((150.0 - v) / 150.0, 0.0, 1.0),
        np.clip(np.minimum((v - 50.0) / 150.0, (350.0 - v) / 150.0), 0.0, 1.0),
        np.clip(np.minimum((v - 200.0) / 150.0, (550.0 - v) / 200.0), 0.0, 1.0),
        np.clip(np.minimum((v - 400.0) / 200.0, (800.0 - v) / 200.0), 0.0, 1.0),
        np.clip((v - 600.0) / 300.0, 0.0, 1.0),
    ], axis=-1)


def out_memberships(x_u=GRID):
    x = np.asarray(x_u, dtype=float)
    return np.stack([
        np.clip((25.0 - x) / 25.0, 0.0, 1.0),
        np.clip(np.minimum((x - 10.0) / 20.0, (50.0 - x) / 20.0), 0.0, 1.0),
        np.clip(np.minimum((x - 30.0) / 20.0, (70.0 - x) / 20.0), 0.0, 1.0),
        np.clip(np.minimum((x - 55.0) / 20.0, (90.0 - x) / 15.0), 0.0, 1.0),
        np.clip((x - 75.0) / 25.0, 0.0, 1.0),
    ], axis=-1)


def fuzzy_mamdani_5level(co_val, nox_val=0.0):
    if not np.isfinite(co_val) or co_val < 0:
        raise ValueError("Konsentrasi CO harus berupa angka nonnegatif.")
    if not np.isfinite(nox_val) or nox_val < 0:
        raise ValueError("Konsentrasi NOx harus berupa angka nonnegatif.")

    co_deg = co_memberships(float(co_val))
    nox_deg = nox_memberships(float(nox_val))
    co_sr, co_tp, co_mn, co_tg, co_st = co_deg
    nox_sr, nox_tp, nox_mn, nox_tg, nox_st = nox_deg

    r1 = min(co_sr, nox_sr)
    r2 = max(min(co_sr, nox_tp), min(co_tp, nox_sr), min(co_tp, nox_tp))
    r3 = max(co_mn, nox_mn)
    r4 = max(co_tg, nox_tg)
    r5 = max(co_st, nox_st)
    rules = np.array([r1, r2, r3, r4, r5], dtype=float)

    out_mf = out_memberships(GRID)
    clipped = np.minimum(rules[None, :], out_mf)
    agg = clipped.max(axis=1)
    total = float(np.sum(agg))
    score = 0.0 if total == 0.0 else float(np.sum(GRID * agg) / total)
    return round(score, 2), GRID, agg, co_deg, nox_deg, rules


def status_from_score(score):
    if score < 25.0:
        return 0
    if score < 45.0:
        return 1
    if score < 65.0:
        return 2
    if score < 85.0:
        return 3
    return 4


def fuzzy_detail(co_val, nox_val=0.0):
    score, x_u, agg, co_deg, nox_deg, rules = fuzzy_mamdani_5level(co_val, nox_val)
    idx = status_from_score(score)
    return score, idx, co_deg, nox_deg, rules, agg


def compute_fuzzy_risk(co_value, nox_value=0.0):
    score, idx, *_ = fuzzy_detail(float(co_value), float(nox_value))
    return score, LEVELS[idx], ICONS[idx], ACTIONS[idx]
