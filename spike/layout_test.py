"""Quick layout test (arm kinematics only, no cloth): for an SO-101 whose base sits h above the board, tilted
forward by `pitch`, with upper arm and forearm scaled by `s`, how much of the towel can the fingertip reach pointing
down, and how high can it lift above it? Usage: layout_test.py"""
import itertools
import os

import mujoco
import numpy as np

import towel as T

N = 120_000                      # random joint samples per design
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


def design(h, pitch_deg, s, rng, hang=False):
    m = arm_model(s)
    d = mujoco.MjData(m)
    site = m.site(SITE).id
    lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
    # base frame in the world: at (ARM_X, ARM_Y, h), pitched forward about y (positive = tipping toward +x, the board)
    c, sn = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    R = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    if hang:  # upside down under a bar (rolled 180 deg about x), still facing +x
        R = R @ np.diag([1.0, -1.0, -1.0])
    base = np.array([T.ARM_X, T.ARM_Y, h])
    xs = np.arange(T.TOWEL_X - 0.15, T.TOWEL_X + 0.15 + 1e-9, CELL)
    ys = np.arange(0.0, 0.15 + 1e-9, CELL)  # the left arm's half of the towel
    low = np.full((len(xs), len(ys)), np.inf)
    top = np.full((len(xs), len(ys)), -np.inf)
    for q in rng.uniform(lo, hi, size=(N, 5)):
        d.qpos[:5] = q
        mujoco.mj_kinematics(m, d)
        p = base + R @ d.site_xpos[site]
        a = R @ d.site_xmat[site].reshape(3, 3)[:, 0]
        if -a[2] < TILT or p[2] < 0:
            continue
        i, j = int(round((p[0] - xs[0]) / CELL)), int(round((p[1] - ys[0]) / CELL))
        if 0 <= i < len(xs) and 0 <= j < len(ys):
            low[i, j] = min(low[i, j], p[2])
            top[i, j] = max(top[i, j], p[2])
    reach = low < 0.02  # fingertip gets within 2 cm of the board here
    lift = np.where(reach, top, 0)
    # shoulder load: worst static gravity torque over shoulder_lift x elbow_flex, gravity turned into the arm's frame
    m.opt.gravity[:] = R.T @ [0, 0, -9.81]
    torque = 0
    for q1, q2 in itertools.product(np.linspace(lo[1], hi[1], 25), np.linspace(lo[2], hi[2], 25)):
        d.qpos[:] = 0
        d.qpos[1], d.qpos[2] = q1, q2
        mujoco.mj_forward(m, d)
        torque = max(torque, abs(d.qfrc_bias[1]))
    return reach.mean(), np.median(lift[:2][reach[:2]]) if reach[:2].any() else 0, \
        np.median(lift[-2:][reach[-2:]]) if reach[-2:].any() else 0, torque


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
