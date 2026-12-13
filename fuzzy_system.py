"""Two-input Mamdani FIS combining CO(GT) (mg/m3) and NOx(GT) (ppb) into monitoring priority."""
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

CO_CENTERS = [0.0, 2.0, 4.0, 7.0, 10.0]       # mg/m3 (UCI median 1.8, P90 4.1, max 11.9)
NOX_CENTERS = [0.0, 150.0, 300.0, 550.0, 800.0]  # ppb (UCI median 180, P75 326, P90 544, max 1479)
IN_CENTERS = CO_CENTERS  # backward-compatible alias
OUT_CENTERS = [0.0, 25.0, 50.0, 75.0, 100.0]
GRID = np.linspace(0.0, 100.0, 201)

# 5x5 Mamdani rule matrix: rows = CO level (0..4), cols = NOx level (0..4) -> output priority index (0..4)
RULE_MATRIX = np.array([
    [0, 1, 2, 3, 4],  # CO Rendah
    [1, 1, 2, 3, 4],  # CO Terpantau
    [2, 2, 3, 3, 4],  # CO Meningkat
    [3, 3, 3, 4, 4],  # CO Tinggi
    [4, 4, 4, 4, 4],  # CO Sangat tinggi
], dtype=int)


def memberships(values, centers):
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("Masukan fuzzy harus berupa angka hingga.")
    c = np.array(centers, dtype=float)
    return np.stack([np.interp(v, c, row) for row in np.eye(len(c))], axis=-1)


def fuzzy_detail(co, nox=0.0):
    if not np.isfinite(co) or co < 0:
        raise ValueError("Konsentrasi CO harus berupa angka nonnegatif.")
    if not np.isfinite(nox) or nox < 0:
        raise ValueError("Konsentrasi NOx harus berupa angka nonnegatif.")
    co_deg = memberships(float(co), CO_CENTERS)
    nox_deg = memberships(float(nox), NOX_CENTERS)
    # 25 Mamdani rules using min (AND) for antecedent firing strength
    firing = np.minimum(co_deg[:, None], nox_deg[None, :])  # shape (5, 5)
    out_strength = np.zeros(len(LEVELS), dtype=float)
    for out_idx in range(len(LEVELS)):
        mask = RULE_MATRIX == out_idx
        out_strength[out_idx] = float(firing[mask].max()) if mask.any() else 0.0
    consequent = memberships(GRID, OUT_CENTERS)
    aggregate = np.minimum(out_strength, consequent).max(axis=1)
    denom = float(np.trapezoid(aggregate, GRID))
    score = float(np.trapezoid(GRID * aggregate, GRID) / denom) if denom > 0 else 0.0
    idx = int(np.argmin(np.abs(np.array(OUT_CENTERS) - score)))
    return score, idx, co_deg, nox_deg, firing, out_strength, aggregate


def compute_fuzzy_risk(co_value, nox_value=0.0):
    score, idx, *_ = fuzzy_detail(float(co_value), float(nox_value))
    return score, LEVELS[idx], ICONS[idx], ACTIONS[idx]


def rule_table_rows(firing):
    rows = []
    rule_no = 1
    for i, co_lbl in enumerate(LEVELS):
        for j, nox_lbl in enumerate(LEVELS):
            out_idx = int(RULE_MATRIX[i, j])
            rows.append({
                "Aturan": f"R{rule_no}",
                "Jika CO": co_lbl,
                "Dan NOx": nox_lbl,
                "Maka Prioritas": LEVELS[out_idx],
                "Aktivasi": round(float(firing[i, j]), 4),
            })
            rule_no += 1
    return rows
