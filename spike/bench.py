"""Sim speed on this machine: fine-towel fold scene, ms per step with 1 process and with k in parallel.
Compare machines (laptop, Colab runtimes) by throughput = k / ms_per_step. Usage: bench.py [k ...]"""
import os
import sys
import time
from multiprocessing import Pool

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["FINE"] = "1"
import mujoco  # noqa: E402

import fold as F  # noqa: E402,F401  (applies the FINE switch to towel.WORLD)
import towel as T  # noqa: E402

STEPS = 400


def one(_):
    m, d = T.build(31, passive=True, friction=1.5, ridge="fold_far")
    for _ in range(100):  # let the towel land on the ridge first
        mujoco.mj_step(m, d)
    t = time.perf_counter()
    for _ in range(STEPS):
        mujoco.mj_step(m, d)
    return (time.perf_counter() - t) / STEPS * 1000


if __name__ == "__main__":
    for k in [int(a) for a in sys.argv[1:]] or [1, os.cpu_count()]:
        with Pool(k) as p:
            ms = sum(p.map(one, range(k))) / k
        print(f"{k} parallel: {ms:.1f} ms/step each, throughput {k / ms * 1000:.0f} steps/s", flush=True)
