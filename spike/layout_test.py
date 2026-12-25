"""Quick layout test (arm kinematics only, no cloth): for an SO-101 whose base sits h above the board, tilted
forward by `pitch`, with upper arm and forearm scaled by `s`, how much of the towel can the fingertip reach pointing
down, and how high can it lift above it? Usage: layout_test.py"""
import itertools
import os

import mujoco
import numpy as np

import towel as T

TILT = np.cos(np.radians(30))    # fingers within 30 deg of straight down
CELL = 0.03                      # towel grid, 3 cm cells
# arm model, its fingertip site, and the shoulder servo's stall torque. SO-101: STS3215 at 7.4 V (12 V: ~2.9 N.m);
# SO-ARM102 (Robonine, third_party/so102): STS3250 at 12 V, its MJCF forcerange
ARM = os.environ.get("ARM", "so101")
XML, SITE, SERVO_NM = {
    "so101": (T.SO101, "gripperframe", 1.9),
    "so102": (T.HERE / "third_party/so102/simulation/mjcf/so_arm_102.xml", "gripper_tip", 4.9),
}[ARM]


def scale_links(spec, s):
    for name in ("lower_arm", "wrist"):  # the next body's offset is the previous link's length
        b = spec.body(name)
        b.pos = [p * s for p in b.pos]


def arm_model(s):
    spec = mujoco.MjSpec.from_file(str(XML))
    scale_links(spec, s)
    return spec.compile()


def ik(m, d, site, target, down, q0, iters=150, w=0.1):
    """Damped least squares: fingertip site at target with its x axis (the fingers) along down, inside joint limits.
    Model frame. Returns q (first nj joints) or None."""
    nj = len(q0)
    lo, hi = m.jnt_range[:nj, 0], m.jnt_range[:nj, 1]
    q = q0.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:nj] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p, a = d.site_xpos[site], d.site_xmat[site][[0, 3, 6]]
        ep = target - p
        if np.linalg.norm(ep) < 0.004 and a @ down > TILT:
            return q
        mujoco.mj_jacSite(m, d, jp, jr, site)
        ax = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        J = np.vstack([jp[:, :nj], -w * ax @ jr[:, :nj]])
        # turn the fingers only while they're outside a 25 deg cone, so a tilt the test accepts doesn't pull the tip away
        e = np.concatenate([ep, w * (down - a) * (a @ down < np.cos(np.radians(25)))])
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lo, hi)
    return None


def coverage(m, site, base, R, rng, nj=5, restarts=8, half=0.15, grids=False):
    """Fingers-down reach over the left arm's half of the towel, by IK per 3 cm cell: (fraction reached, median lift
    near edge, median lift far edge). Lift = the highest the fingertip gets over the cell, pointing down (1 cm steps).
    base and R place the model's origin in the world. Poses with any body origin below the board are rejected."""
    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[:nj, 0], m.jnt_range[:nj, 1]
    down = R.T @ [0, 0, -1.0]

    def solve(pw, q_warm):
        for k in range(restarts + (q_warm is not None)):
            q0 = q_warm if (k == 0 and q_warm is not None) else rng.uniform(lo, hi)
            q = ik(m, d, site, R.T @ (pw - base), down, q0)
            if q is not None and (base[2] + (d.xpos[1:] @ R.T)[:, 2]).min() > -0.005:
                return q
        return None

    # cloth square of side 2*half, near edge where the test towel's is (x = -0.17); the left arm's half of it
    xs = np.arange(T.TOWEL_X - 0.15, T.TOWEL_X - 0.15 + 2 * half + 1e-9, CELL)
    ys = np.arange(0.0, half + 1e-9, CELL)
    lift = np.zeros((len(xs), len(ys)))
    reach = np.zeros_like(lift, bool)
    for (i, x), (j, y) in itertools.product(enumerate(xs), enumerate(ys)):
        q = solve(np.array([x, y, 0.01]), None)
        if q is None:
            continue
        reach[i, j] = True
        z_ok, z_bad = 0.01, 0.9
        while z_bad - z_ok > 0.01:  # highest fingers-down pose over the cell (assumes one height interval)
            z = (z_ok + z_bad) / 2
            q2 = solve(np.array([x, y, z]), q)
            z_ok, z_bad, q = (z, z_bad, q2) if q2 is not None else (z_ok, z, q)
        lift[i, j] = z_ok
    if grids:  # per-cell results: cell x and y coordinates, reached, lift
        return xs, ys, reach, lift
    return reach.mean(), np.median(lift[:2][reach[:2]]) if reach[:2].any() else 0, \
        np.median(lift[-2:][reach[-2:]]) if reach[-2:].any() else 0


def design(h, pitch_deg, s, rng, hang=False):
    m = arm_model(s)
    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
    # base frame in the world: at (ARM_X, ARM_Y, h), pitched forward about y (positive = tipping toward +x, the board)
    c, sn = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    R = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    if hang:  # upside down under a bar (rolled 180 deg about x), still facing +x
        R = R @ np.diag([1.0, -1.0, -1.0])
    cov, near, far = coverage(m, m.site(SITE).id, np.array([T.ARM_X, T.ARM_Y, h]), R, rng)
    # shoulder load: worst static gravity torque over shoulder_lift x elbow_flex, gravity turned into the arm's frame
    m.opt.gravity[:] = R.T @ [0, 0, -9.81]
    torque = 0
    for q1, q2 in itertools.product(np.linspace(lo[1], hi[1], 25), np.linspace(lo[2], hi[2], 25)):
        d.qpos[:] = 0
        d.qpos[1], d.qpos[2] = q1, q2
        mujoco.mj_forward(m, d)
        torque = max(torque, abs(d.qfrc_bias[1]))
    return cov, near, far, torque


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(0)
    if "hang" in sys.argv[1:]:  # arms hanging from an overhead bar, base h above the board
        designs = [(h, 0, s, True) for h, s in itertools.product((0.30, 0.40, 0.50, 0.60), (1.0, 1.3))]
    else:
        designs = [(h, p, s, False) for h, p, s in itertools.product((0.0, 0.15, 0.25, 0.35), (0, 45), (1.0, 1.3, 1.5))]
    print(f"{'mount':>7} {'base height':>11} {'tilt':>5} {'links':>5} | {'towel reached':>13} {'lift, near edge':>15} "
          f"{'lift, far edge':>14} | shoulder load")
    for h, pitch, s, hang in designs:
        cov, near, far, tq = design(h, pitch, s, rng, hang)
        print(f"{'hanging' if hang else 'upright':>7} {h * 100:8.0f} cm {pitch:4d}° {s:5.1f} | {cov * 100:12.0f}% "
              f"{near * 100:12.0f} cm {far * 100:11.0f} cm | {tq:.2f} N.m ({tq / SERVO_NM * 100:.0f}% of servo)", flush=True)
