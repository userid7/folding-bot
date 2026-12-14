"""Cheap teacher RL: cross-entropy search over a few fold-B numbers, scored over every test cloth.

  python spike/search.py 4 6     # 4 generations of 6 candidates (~20 min per candidate on 4 cores)

Each candidate runs fold B on the same 8 towel offsets x every cloth in fold.CLOTHS (common random numbers, so
candidates differ by their numbers, not their luck). The best is then re-scored on 16 new offsets it never saw.
Every evaluation is appended to out/search_B.jsonl.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import fold as F
import towel as T

# name: (low, high, start). Start = the hand-tuned values in fold.STRATEGIES["B"].
PARAMS = {
    "deep_z": (-0.012, 0.0, -0.005),    # 1st grab: extra depth below the crest top
    "near_x": (-0.012, 0.0, -0.005),    # 2nd grab: shift toward the robot
    "near_lo": (0.012, 0.022, 0.018),   # overhang band where the deep grab goes first
    "near_hi": (0.022, 0.034, 0.027),
    "place_x": (-0.025, 0.025, 0.0),    # shift of "over" and "down" along x (+ = farther from the robot)
    "lift_z": (0.015, 0.05, 0.03),      # lift height above the grab point
}
LOG = T.OUT / "search_B.jsonl"


def strategy(p):
    b = F.STRATEGIES["B"]
    return {**b,
            "attempts": [([0, 0, p["deep_z"]], (+1,)), ([p["near_x"], 0, 0], (+1,)), ([0, 0, 0], (-1, +1))],
            "near_first": (p["near_lo"], p["near_hi"]),
            "offsets": {**b["offsets"], "lift": [b["offsets"]["lift"][0], 0, p["lift_z"]]},
            "place_offsets": {k: [o[0] + (p["place_x"] if k in ("over", "down") else 0), o[1], o[2]]
                              for k, o in b["place_offsets"].items()}}


def reward(r):
    """1 success; folded 0.5-1 by corner error (6 cm -> 0.5, 3 cm -> 1); grasped but not folded 0.25; else 0."""
    if not r["ok"]:
        return 0.0
    if r["success"]:
        return 1.0
    if r["folded"]:
        return 0.5 + 0.5 * float(np.clip((6 - r["corner_err_cm"]) / 3, 0, 1))
    return 0.25


def _one(job):
    p, cloth, dx = job
    F.STRATEGIES["search"] = strategy(p)
    return reward(F.fold_trial("search", dx=dx, cloth=F.CLOTHS[cloth]))


def evaluate(pool, p, dxs, tag):
    t = time.time()
    rs = pool.map(_one, [(p, c, dx) for c in F.CLOTHS for dx in dxs])
    row = {"tag": tag, "score": float(np.mean(rs)), "per_cloth": {c: float(np.mean(rs[i * len(dxs):(i + 1) * len(dxs)]))
           for i, c in enumerate(F.CLOTHS)}, "params": p, "minutes": round((time.time() - t) / 60, 1)}
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{tag:12} score {row['score']:.3f}  {row['per_cloth']}  ({row['minutes']} min)", flush=True)
    return row["score"]


def main(generations, popsize):
    os.environ["OMP_NUM_THREADS"] = "1"
    if os.name == "nt":  # keep Windows awake while this process runs (closing the lid may still sleep)
        import ctypes  # noqa: PLC0415
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | SYSTEM_REQUIRED
    rng = np.random.default_rng(0)
    dxs = list(np.random.default_rng(0).uniform(-0.01, 0.01, 8))   # = fold.py sweep offsets
    held_out = list(np.random.default_rng(1).uniform(-0.01, 0.01, 16))
    names = list(PARAMS)
    lo, hi = np.array([PARAMS[n][0] for n in names]), np.array([PARAMS[n][1] for n in names])
    mu, sigma = np.array([PARAMS[n][2] for n in names]), (hi - lo) / 4
    best = (-1.0, None)
    with Pool(4) as pool:  # 4 physical cores
        for g in range(generations):
            cands = [mu] + [np.clip(rng.normal(mu, sigma), lo, hi) for _ in range(popsize - 1)]  # keep the mean
            scored = []
            for i, x in enumerate(cands):
                p = {n: float(v) for n, v in zip(names, x)}
                s = evaluate(pool, p, dxs, f"gen{g}.{i}")
                scored.append((s, x))
                best = max(best, (s, p), key=lambda t: t[0])
            elite = np.array([x for _, x in sorted(scored, key=lambda t: -t[0])[:max(2, popsize // 3)]])
            mu, sigma = elite.mean(0), np.maximum(elite.std(0), (hi - lo) / 20)
        print("best on the search offsets:", best)
        evaluate(pool, best[1], held_out, "best_heldout")
        evaluate(pool, {n: PARAMS[n][2] for n in names}, held_out, "start_heldout")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
