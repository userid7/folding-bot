"""Scripted two-arm half-fold, with several folding strategies to compare.

  A  push:    pinch the near edge, lay it onto the far edge
  B  pull:    pinch the far edge, pull it back onto the near edge ("pull toward yourself")
  C  regrasp: A, then each arm re-pinches its near corner and drags it onto the far corner

The expert reads true sim state (vertex positions); the policy will only get cameras and joint angles.

Usage:
  python spike/fold.py [A|B|C]              # one fold, prints metrics, saves before/after head images
  python spike/fold.py compare 10           # 10 randomized trials of every strategy
  python spike/fold.py trials 10 [A|B|C]    # 10 randomized trials of one strategy
  python spike/fold.py sweep 8 B [soft,thin]  # 8 trials x every test cloth (CLOTHS), in parallel
  python spike/fold.py watch [A|B|C]        # watch one fold in the viewer
  python spike/fold.py stereo [A|B|C]       # same, plus the stereo head window
"""
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

import towel as T

TIPS = bool(os.environ.get("TIPS"))
if TIPS:  # flat replacement fingertips (fingertips.py) instead of the stock jaw tips
    import fingertips as FT  # noqa: E402
    T.ARM_MOD = FT.add_fingertips
FINE = bool(os.environ.get("FINE"))  # 31x31 towel, 1 mm contact radius: the 15x15 one is a 6 mm mat to thin pads
if FINE:
    assert T.WORLD.count('radius="0.003"') == 1
    T.WORLD = T.WORLD.replace('radius="0.003"', 'radius="0.001"')

OPEN, CLOSED = 0.5, -0.17  # gripper joint: 55 mm tip gap; fully closed (4 mm < 6 mm cloth thickness)
# grasp points on the crest, 4 cm inboard of the corners. Closer (grid vertex at 0.129) is out of reach from
# above at the near edge: too near the arm base
GRASP_Y = 0.11
ARMS = (("left/", 1), ("right/", -1))
GRASP_TOL, AIR_TOL = 0.002, 0.005  # max IK fingertip error (m) at the pinch and at free-air waypoints
MIN_RISE = 0.015  # a pinched vertex must rise this much at "lift", or the grasp counts as missed (B lifts ~3 cm)
NUDGES = ([0, 0, 0], [0.005, 0, 0], [-0.005, 0, 0])  # "at" shift per attempt: retry beside a missed spot
STEPS = [("above", OPEN, 1.2), ("at", OPEN, 0.8), ("at", CLOSED, 0.6), ("lift", CLOSED, 0.8),
         ("carry", CLOSED, 1.2), ("over", CLOSED, 1.0), ("down", CLOSED, 0.6), ("down", OPEN, 0.5),
         ("retreat", OPEN, 0.8)]

# Waypoint heights are capped by reach: with fingers within 30 deg of down, the SO-101 manages ~8 cm above the
# near edge, ~8-10 cm midway and only ~3-4 cm above the far edge. So moves near the edges go diagonally.
# jaw: which side the moving jaw sits on along x. +1 (far side) held the near-edge pinch; the right arm lost
# the cloth on every carry with -1. For the far-edge pinch it is a guess, mirrored: the towel body side.
STRATEGIES = {
    "A": {"ridge": "fold", "jaw": +1, "regrasp": False, "offsets": {
        "above": [0, 0, 0.06], "at": [0, 0, -0.010], "lift": [0.03, 0, 0.06]},
        "place_offsets": {"over": [0, 0, 0.03], "down": [0, 0, 0.02], "retreat": [-0.05, 0, 0.05]}},
    # attempts: (nudge added to "at", jaw sides in order). Grab probe 2026-12-13 (3 test cloths x 5 towel
    # offsets): "deeper" holds in the middle offsets, "near" at the extremes; together 15/15 (the old first try 6/15).
    "B": {"ridge": "fold_far", "jaw": (-1, +1), "regrasp": False, "grasp_y": 0.13,
          "attempts": [([0, 0, -0.005], (+1,)), ([-0.005, 0, 0], (+1,)), ([0, 0, 0], (-1, +1))],
          # but a miss disturbs the cloth, so pick the first try from the overhang past the ridge: "near" held at
          # 1.6 and 3.0 cm, "deeper" at 2.0-2.4 cm. shortcut: thresholds from 15 probe cells, tune by search.
          "near_first": (0.018, 0.027), "offsets": {
        "above": [-0.02, 0, 0.02], "at": [0, 0, -0.005], "lift": [-0.04, 0, 0.03]},
        "place_offsets": {"over": [0, 0, 0.05], "down": [0, 0, 0.02], "retreat": [0.04, 0, 0.05]}},
}
STRATEGIES["C"] = {**STRATEGIES["A"], "regrasp": True}

# cloth test set (towel.CLOTH values). Spans the plausible range until the real towel is measured.
# thin/stiff: Blanco-Mulero et al. 2024 (RA-L, arXiv 2310.09543) fitted MuJoCo towel, dynamic set; "thin" scales
# young by our/their areal density (0.56 vs 15.1 kg/m2: their fitted mass is not physical), "stiff" is unscaled.
CLOTHS = {
    "soft": {"young": 3e3, "poisson": 0.2, "thickness": 1.5e-3, "damping": 0.01},  # the original guess
    "thin": {"young": 3.1e3, "poisson": 0.48, "thickness": 8.4e-4, "damping": 0.01},
    "stiff": {"young": 8.46e4, "poisson": 0.48, "thickness": 8.4e-4, "damping": 0.01},
}


def corners(v):
    """Indices of the towel's corners in its initial layout: near/far x (-x is near the robot), left/right y."""
    pick = lambda fx, fy: int(np.argmax(fx * v[:, 0] + fy * v[:, 1]))  # noqa: E731
    return {"near_left": pick(-1, 1), "near_right": pick(-1, -1), "far_left": pick(1, 1), "far_right": pick(1, -1)}


_IK_MODEL = []


def ik_model():
    if not _IK_MODEL:
        _IK_MODEL.append(T.build(2)[0])
    return _IK_MODEL[0]


def solve(m, d, targets, jaw):
    """IK for {prefix: {waypoint: xyz}}. Wrist roll per arm is fixed by the 'at' waypoint and the jaw side.
    Returns ({prefix: {waypoint: q}}, worst (error / tolerance, name)): above 1 means unreachable."""
    mk = ik_model()  # same arms, 2x2-vertex towel: IK only needs arm kinematics (2.5x faster, same answers)
    scratch = mujoco.MjData(mk)
    for prefix, _ in ARMS:
        scratch.qpos[T.arm_idx(mk, prefix)[0]] = d.qpos[T.arm_idx(m, prefix)[0]]
    m = mk
    qs, worst = {}, (0.0, "")
    for prefix, wps in targets.items():
        roll = T.best_roll(m, scratch, prefix, np.asarray(wps["at"], float), axis=[jaw, 0, 0], signed=True)
        qs[prefix] = {}
        for name, p in wps.items():
            qs[prefix][name], err = T.ik(m, scratch, prefix, np.asarray(p, float), roll)
            # the pinch must be precise; waypoints in free air may be a few mm off
            worst = max(worst, (err / (GRASP_TOL if name == "at" else AIR_TOL), prefix + name))
    return qs, worst


def fold_targets(v, strat, nudge=(0, 0, 0)):
    """Waypoints for the main fold: pinch the crest, mirror it across the towel's centre line."""
    targets, grasped = {}, {}
    for prefix, side in ARMS:
        # aim at the top of the fold, not its slope: picking any raised vertex near the grasp y sometimes chose
        # one on the slope, and the jaws closed beside the fold (every A miss in the strategy comparison).
        # So: the column of vertices nearest the grasp y, then its highest vertex.
        y = side * strat.get("grasp_y", GRASP_Y)
        column = np.flatnonzero(np.abs(v[:, 1] - v[np.argmin(np.abs(v[:, 1] - y)), 1]) < 0.005)

        k = int(column[np.argmax(v[column, 2])])
        g = v[k].copy()
        # mirror across the towel's actual centre line (its flat near edge + half a side), not the default
        # TOWEL_X: that put shifted towels' corners off by ~2x the shift (sweep 2026-12-13, gap_x vs dx)
        centre = v[:, 0].min() + T.TOWEL / 2
        place = np.array([2 * centre - g[0], g[1], 0.0])
        mid = (g + place) / 2
        targets[prefix] = {**{n: g + o + (nudge if n == "at" else 0) for n, o in strat["offsets"].items()},
                           "carry": [mid[0], mid[1], 0.08],
                           **{n: place + o for n, o in strat["place_offsets"].items()}}
        grasped[prefix] = k
    return targets, grasped


def regrasp_targets(v, c):
    """Second pass for C: each arm pinches its (now short-landed) near corner and drags it onto the far corner."""
    targets = {}
    for prefix, side in ARMS:
        s = "left" if side > 0 else "right"
        p, f = v[c[f"near_{s}"]].copy(), v[c[f"far_{s}"]].copy()
        targets[prefix] = {"above": p + [0, 0, 0.03], "at": p + [0, 0, -0.004], "lift": p + [0, 0, 0.03],
                           "carry": (p + f) / 2 + [0, 0, 0.03], "over": f + [0, 0, 0.03],
                           "down": f + [0, 0, 0.012], "retreat": f + [-0.05, 0, 0.04]}
    return targets


def run(m, d, qs, grasped=None):
    """Execute STEPS for both arms. Returns (ok, reason, min rise of grasped vertices at lift).
    A missed grasp (rise < MIN_RISE) aborts: open, back to "above", let the cloth settle, reason "missed"."""
    both = lambda wp, grip: {p: (qs[p][wp], grip) for p, _ in ARMS}  # noqa: E731
    rise = None
    z0 = {p: d.flexvert_xpos[k, 2] for p, k in (grasped or {}).items()}
    for wp, grip, secs in STEPS:
        if not T.move_arms(m, d, both(wp, grip), secs):
            return False, f"sim unhealthy during {wp}", rise
        if wp == "lift" and grasped:
            rise = min(d.flexvert_xpos[k, 2] - z0[p] for p, k in grasped.items())
            if rise < MIN_RISE:
                if not T.move_arms(m, d, both("above", OPEN), 1.0):
                    return False, "sim unhealthy releasing a missed grasp", rise
                T.settle(m, d)
                return False, "missed", rise
    T.settle(m, d)  # let the cloth settle after release
    return True, "", rise


def fold_trial(strategy="A", friction=1.5, dx=0.0, save=False, cloth=None):
    """One fold. dx shifts the towel's start position along x, cloth replaces towel.CLOTH (domain
    randomization). Returns a metrics dict."""
    strat = STRATEGIES[strategy]
    # shortcut: patches the module constant; only the towel moves, the ridge stays put. Upgrade to a
    # build() argument once more randomization (y shift, rotation, cloth params) is added.
    T.TOWEL_X, saved = T.TOWEL_X + dx, T.TOWEL_X
    T.CLOTH, saved_cloth = cloth or T.CLOTH, T.CLOTH
    try:
        m, d = T.build(31 if FINE else 15, passive=True, friction=friction, ridge=strat["ridge"])
    finally:
        T.TOWEL_X, T.CLOTH = saved, saved_cloth
    for _ in range(500):  # settle over the ridge (environment reset: not recorded)
        mujoco.mj_step(m, d)
    c = corners(d.flexvert_xpos)
    if save:
        head_image(m, d, f"fold_{strategy}_before.png")
    # default: retry beside a missed spot, each retry starting from the next jaw side
    attempts = strat.get("attempts") or [(n, np.roll(np.atleast_1d(strat["jaw"]), -i)) for i, n in enumerate(NUDGES)]
    if "near_first" in strat:
        overhang = d.flexvert_xpos[:, 0].max() - (2 * T.TOWEL_X - T.NEAR_RIDGE_X)  # far edge past the fold_far ridge
        if not strat["near_first"][0] <= overhang <= strat["near_first"][1]:
            attempts = [attempts[1], attempts[0], *attempts[2:]]
    for attempt, (nudge, jaws) in enumerate(attempts):  # retry a missed grasp from the cloth's new state
        targets, grasped = fold_targets(d.flexvert_xpos, strat, np.array(nudge))
        for jaw in jaws:
            qs, worst = solve(m, d, targets, jaw)
            if worst[0] <= 1:
                break
        if worst[0] > 1:
            return {"ok": False, "reason": f"unreachable: {worst[1]} IK error {worst[0]:.1f}x tolerance"}
        ok, reason, rise = run(m, d, qs, grasped)
        if reason != "missed":
            break
    if not ok:
        go_home(m, d)
        return {"ok": False, "reason": f"{reason} after {attempt + 1} attempts"}
    res = {"ok": True, "lifted_cm": rise * 100, "attempts": attempt + 1, **score(d.flexvert_xpos, c)}
    if strat["regrasp"]:
        res["before_regrasp"] = score(d.flexvert_xpos, c)
        qs2, worst2 = solve(m, d, regrasp_targets(d.flexvert_xpos, c), jaw=+1)
        if worst2[0] > 1:
            res["regrasp"] = f"skipped, unreachable: {worst2[1]} {worst2[0]:.1f}x tolerance"
        else:
            ok, reason, _ = run(m, d, qs2)
            res["regrasp"] = "done" if ok else reason
            res.update(score(d.flexvert_xpos, c))
    go_home(m, d)
    res.update(score(d.flexvert_xpos, c))  # in case going home disturbed the cloth
    if save:
        head_image(m, d, f"fold_{strategy}_after.png")
    return res


def go_home(m, d):
    """End every demo at the start pose, so the next one (or the policy) starts from the same place."""
    T.move_arms(m, d, {p: (T.HOME, OPEN) for p, _ in ARMS}, 1.5)


def score(v, c):
    """Folded = towel depth under 60% of its side. Success = folded and each moved corner within 3 cm of its
    partner (which corner moved does not matter: the metric is symmetric)."""
    corner_err = np.mean([np.linalg.norm(v[c[f"near_{s}"], :2] - v[c[f"far_{s}"], :2]) for s in ("left", "right")])
    # signed x gap far minus near corner: > 0 the far corners stopped short (B), < 0 they overshot
    gap_x = np.mean([v[c[f"far_{s}"], 0] - v[c[f"near_{s}"], 0] for s in ("left", "right")])
    depth = np.ptp(v[:, 0])
    return {"corner_err_cm": corner_err * 100, "gap_x_cm": gap_x * 100, "depth_cm": depth * 100,
            "folded": bool(depth < 0.6 * T.TOWEL), "success": bool(corner_err < 0.03 and depth < 0.6 * T.TOWEL)}


def head_image(m, d, name):
    from PIL import Image  # noqa: PLC0415
    r = mujoco.Renderer(m, 240, 320)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    eyes = []
    for cam in ("eye_left", "eye_right"):
        r.update_scene(d, camera=cam)
        eyes.append(r.render())
    T.OUT.mkdir(exist_ok=True)
    Image.fromarray(np.hstack(eyes)).save(T.OUT / name)
    r.close()


def cmd_trials(n, strategy):
    rng = np.random.default_rng(0)  # same towel offsets for every strategy
    results = []
    for i in range(n):
        dx = rng.uniform(-0.01, 0.01)
        res = fold_trial(strategy, dx=dx)
        results.append(res)
        if res["ok"]:
            detail = (f"tries {res['attempts']}, lifted {res['lifted_cm']:.1f} cm, corner err {res['corner_err_cm']:.1f} cm, "
                      f"depth {res['depth_cm']:.1f} cm")
            if "regrasp" in res:
                detail += f" (before regrasp {res['before_regrasp']['corner_err_cm']:.1f} cm; regrasp {res['regrasp']})"
        else:
            detail = res["reason"]
        verdict = "SUCCESS" if res.get("success") else "folded" if res.get("folded") else "fail"
        print(f"  {strategy} trial {i}: dx={dx * 100:+.1f} cm  {verdict:7}  {detail}")
    ok = [r for r in results if r["ok"]]
    print(f"{strategy}: success {sum(r['success'] for r in ok)}/{n}, folded {sum(r['folded'] for r in ok)}/{n}, "
          f"median corner err {np.median([r['corner_err_cm'] for r in ok]) if ok else float('nan'):.1f} cm, "
          f"unreachable/unhealthy {n - len(ok)}")


def _sweep_one(args):
    strategy, cloth, dx = args
    return cloth, dx, fold_trial(strategy, dx=dx, cloth=CLOTHS[cloth])


def cmd_sweep(n, strategy, cloths=tuple(CLOTHS)):
    """n towel offsets x every test cloth, in parallel. Same offsets as cmd_trials."""
    from multiprocessing import Pool  # noqa: PLC0415
    rng = np.random.default_rng(0)
    dxs = [rng.uniform(-0.01, 0.01) for _ in range(n)]
    os.environ["OMP_NUM_THREADS"] = "1"  # workers inherit it; numpy threads only fight the sim for cores
    # each finished trial is appended at once, and a re-run skips trials already in the log (PC restarts, Colab
    # disconnects). Set SWEEP_LOG to keep runs apart, e.g. on Google Drive.
    log = Path(os.environ.get("SWEEP_LOG") or T.OUT / f"sweep_{strategy}{'_tips' if TIPS else ''}{'_fine' if FINE else ''}.jsonl")
    done = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    out = [(r["cloth"], r["dx"], r) for r in done]
    todo = [(strategy, c, dx) for c in cloths for dx in dxs
            if not any(r["cloth"] == c and abs(r["dx"] - dx) < 1e-12 for r in done)]
    print(f"{log}: {len(done)} done, {len(todo)} to run", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("WORKERS", 4))  # 4 physical cores (i7-1165G7); more processes only slow each one
    with Pool(workers) as pool, log.open("a") as f:
        for cloth, dx, r in pool.imap_unordered(_sweep_one, todo):
            f.write(json.dumps({"cloth": cloth, "dx": dx, **r}, default=float) + "\n")
            f.flush()
            print(f"  {cloth} dx {dx * 100:+.1f}: {'SUCCESS' if r.get('success') else 'folded' if r.get('folded') else r.get('reason', 'fail')}", flush=True)
            out.append((cloth, dx, r))
    for cloth in cloths:
        rows = [(dx, r) for c, dx, r in out if c == cloth and any(abs(dx - d) < 1e-12 for d in dxs)]
        verdicts = ["S" if r.get("success") else "f" if r.get("folded") else "." for _, r in sorted(rows, key=lambda t: t[0])]
        ok = [r for _, r in rows if r["ok"]]
        print(f"{strategy} {cloth:5}: success {sum(r['success'] for r in ok)}/{n}, folded {sum(r['folded'] for r in ok)}/{n}, "
              f"by dx (low->high) {''.join(verdicts)}")
        for dx, r in sorted(rows, key=lambda t: t[0]):
            det = r["reason"] if not r["ok"] else f"tries {r['attempts']}, err {r['corner_err_cm']:.1f}, gap_x {r['gap_x_cm']:+.1f}, depth {r['depth_cm']:.0f}"
            print(f"    dx {dx * 100:+.1f}  {det}")


def cmd_watch(strategy, stereo=False):
    import mujoco.viewer  # noqa: PLC0415
    real_build = T.build

    def build_and_open(*a, **k):
        m, d = real_build(*a, **k)
        T.VIEWER = mujoco.viewer.launch_passive(m, d)
        if stereo:
            T.STEREO = T.stereo_window(m)
        return m, d

    T.build = build_and_open
    print(fold_trial(strategy))
    print("Close the viewer window to exit.")
    while T.VIEWER.is_running():
        time.sleep(0.1)


if __name__ == "__main__":
    args = sys.argv[1:] or ["A"]
    if args[0] == "compare":
        for s in STRATEGIES:
            cmd_trials(int(args[1]) if len(args) > 1 else 10, s)
    elif args[0] == "trials":
        cmd_trials(int(args[1]) if len(args) > 1 else 10, args[2] if len(args) > 2 else "A")
    elif args[0] == "sweep":  # sweep 8 B [soft,thin]
        cmd_sweep(int(args[1]), args[2] if len(args) > 2 else "B", *([args[3].split(",")] if len(args) > 3 else []))
    elif args[0] in ("watch", "stereo"):
        cmd_watch(args[1] if len(args) > 1 else "A", stereo=args[0] == "stereo")
    else:
        print(fold_trial(args[0], save=True))
