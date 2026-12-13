"""Validation-only GA (feature selection) and 6-hyperparameter PSO searches."""
import numpy as np

from air_data import FEATURES
from recurrent import BASE

POP, GENERATIONS = 8, 6
PARTICLES, ROUNDS = 6, 6
SEEDS = (7, 19, 42)
PENALTY = 0.03

LENGTHS = (4, 6, 8)
UNITS = (8, 12, 16, 20, 24, 32)
BATCH_SIZES = (32, 64, 128, 256)

GA_CONFIG = {
    "population": POP,
    "generations": GENERATIONS,
    "tournament_k": 3,
    "crossover_rate": 0.80,
    "mutation_rate": round(1.0 / len(FEATURES), 4),
    "elitism": 1,
    "complexity_penalty": PENALTY,
    "seeds": list(SEEDS),
}

PSO_CONFIG = {
    "particles": PARTICLES,
    "iterations": ROUNDS,
    "inertia_w": 0.65,
    "cognitive_c1": 1.40,
    "social_c2": 1.40,
    "v_max": 0.35,
    "dimensions": 6,
    "search_space": {
        "length": list(LENGTHS),
        "units": list(UNITS),
        "lr": [0.001, 0.01],
        "dropout": [0.0, 0.30],
        "batch_size": list(BATCH_SIZES),
        "l2": [1e-5, 1e-2],
    },
    "seeds": list(SEEDS),
}


def genetic(score, seed, penalty_scale=1.0):
    rng = np.random.default_rng(seed)
    n = len(FEATURES)
    pop = rng.integers(0, 2, (POP, n)).astype(bool)
    pop[0] = True
    history, records = [], []
    penalty = PENALTY * penalty_scale
    for gen in range(1, GENERATIONS + 1):
        for mask in pop:
            if not mask.any():
                mask[rng.integers(n)] = True
        fitness = []
        for mask in pop:
            error = score(tuple(np.flatnonzero(mask)), BASE)
            cost = error + penalty * mask.sum() / n
            fitness.append(cost)
            records.append({
                "generation": gen,
                "bits": "".join(map(str, mask.astype(int))),
                "val_rmse": float(error),
                "fitness": float(cost),
            })
        elite = pop[np.argmin(fitness)].copy()
        history.append(float(min(fitness)))
        new = [elite]

        def tournament():
            ids = rng.choice(POP, size=3, replace=False)
            return pop[ids[np.argmin(np.asarray(fitness)[ids])]]

        while len(new) < POP:
            left, right = tournament(), tournament()
            child = left.copy()
            if rng.random() < 0.8:
                cut = rng.integers(1, n)
                child[cut:] = right[cut:]
            child ^= rng.random(n) < 1 / n
            new.append(child)
        pop = np.asarray(new)
    selected = [FEATURES[i] for i in np.flatnonzero(elite)]
    unselected = [f for f in FEATURES if f not in selected]
    return {
        "seed": seed,
        "bits": "".join(map(str, elite.astype(int))),
        "features": selected,
        "unselected_features": unselected,
        "fitness": history[-1],
        "history": history,
        "candidates": records,
    }


def decode(position):
    length, units, rate, drop, bsize, l2_pos = position
    return {
        "length": LENGTHS[round(float(length) * (len(LENGTHS) - 1))],
        "units": UNITS[round(float(units) * (len(UNITS) - 1))],
        "lr": round(float(10 ** (-3 + float(rate))), 5),
        "dropout": round(0.30 * float(drop), 2),
        "batch_size": BATCH_SIZES[round(float(bsize) * (len(BATCH_SIZES) - 1))],
        "l2": round(float(10 ** (-5 + 3.0 * float(l2_pos))), 6),
    }


def swarm(score, indices, seed):
    rng = np.random.default_rng(seed)
    pos = rng.random((PARTICLES, 6))
    vel = rng.uniform(-0.15, 0.15, size=pos.shape)
    pbest, p_cost = pos.copy(), np.full(PARTICLES, np.inf)
    history, records = [], []
    w = PSO_CONFIG["inertia_w"]
    c1 = PSO_CONFIG["cognitive_c1"]
    c2 = PSO_CONFIG["social_c2"]
    vmax = PSO_CONFIG["v_max"]
    for iteration in range(1, ROUNDS + 1):
        for i, particle in enumerate(pos):
            params = decode(particle)
            cost = score(indices, params)
            records.append({
                "iteration": iteration,
                "particle": i + 1,
                "params": params,
                "position": particle.tolist(),
                "val_rmse": float(cost),
            })
            if cost < p_cost[i]:
                p_cost[i], pbest[i] = cost, particle.copy()
        best = pbest[np.argmin(p_cost)].copy()
        history.append(float(np.min(p_cost)))
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = np.clip(w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (best - pos), -vmax, vmax)
        pos = np.clip(pos + vel, 0.0, 1.0)
    return {
        "seed": seed,
        "parameters": decode(best),
        "fitness": history[-1],
        "history": history,
        "candidates": records,
    }
