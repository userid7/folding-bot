"""MuJoCo spike: two SO-101 arms, a coarse towel, and a locked stereo pan-tilt head.

Usage:
  python spike/towel.py speed           # realtime factor and stability for several towel resolutions
  python spike/towel.py render          # time rendering of both head cameras and save PNGs to spike/out/
  python spike/towel.py grasp           # scripted pinch-and-lift of a towel corner, friction only (no weld)
  python spike/towel.py view            # interactive viewer: double-click a body, Ctrl+right-drag to pull it
  python spike/towel.py watch [x]       # watch one grasp trial live (x = grasp point along the crest, -0.09 to 0.01)
  python spike/towel.py stereo [x]      # same, plus a window with what the stereo head sees (needs opencv-python)
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
SO101 = HERE / "third_party/menagerie/robotstudio_so101/so101.xml"
OUT = HERE / "out"
TOWEL = 0.30  # side of the square towel, metres
# Workstation (z = 0 is the ironing board's top surface; the floor is BOARD_H below):
# the board's long axis runs left-right (y). A separate robot stand sits in front of it (-x), like a
# person standing at the board: two arms at "shoulders" facing +x, and a head on a mast behind them.
BOARD_H = 0.85  # board height above the floor
ARM_X, ARM_Y = -0.20, 0.22  # arm bases: on the stand's shelf. Their front 4.5 cm reaches over the board (edge x = -0.18)
ARM_Z = 0.02  # stand option A (2026-12-25): bases on shelf pads 2 cm up, overhanging the board; moving the arms
              # back onto their own stand instead lost the middle of the far edge (reach check, 2 of 28 points)
TOWEL_X = -0.02  # towel centre; its far edge (x = 0.13) is near the arms' reach limit
RIDGE_X = (-0.10, 0.02)  # x-span of the grasp-test ridge, under the left arm (+y side)
NEAR_RIDGE_X = TOWEL_X - TOWEL / 2 + 0.025  # fold scene: ridge along the towel's near edge, 2.5 cm inboard
RIDGES = {  # capsule fromto, z = capsule radius so it rests on the board
    "test": f"{RIDGE_X[0]} 0.125 0.0075 {RIDGE_X[1]} 0.125 0.0075",
    "fold": f"{NEAR_RIDGE_X} -0.13 0.0075 {NEAR_RIDGE_X} 0.13 0.0075",
    "fold_far": f"{2 * TOWEL_X - NEAR_RIDGE_X} -0.13 0.0075 {2 * TOWEL_X - NEAR_RIDGE_X} 0.13 0.0075",  # mirror
    "none": "0 -0.13 -0.3 0 0.13 -0.3",  # parked under the floor: a flat towel, as on a real ironing board
}

WORLD = """
<mujoco model="towel_spike">
  <option timestep="{dt}" integrator="discrete" solver="Newton" cone="elliptic" impratio="10"/>
  <size memory="200M"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <default>
    <default class="prop"><geom contype="0" conaffinity="0" rgba=".35 .35 .38 1"/></default>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="2 2 0.01" pos="0 0 -{board_h}" rgba=".55 .5 .45 1"/>
    <!-- ironing board: 1.2 x 0.36 m padded top, rounded nose at +y, X-legs (legs are visual only) -->
    <geom name="board" type="box" size="0.18 0.5 0.01" pos="0 -0.1 -0.01" rgba=".85 .85 .9 1" friction="0.9"/>
    <geom name="board_nose" type="cylinder" size="0.18 0.01" pos="0 0.4 -0.01" rgba=".85 .85 .9 1" friction="0.9"/>
    <geom class="prop" type="capsule" fromto="0 -0.45 -0.03 0 0.15 -{board_h}" size="0.012"/>
    <geom class="prop" type="capsule" fromto="0 0.15 -0.03 0 -0.45 -{board_h}" size="0.012"/>
    <!-- robot stand (separate from the board): base on the floor, mast, shoulder bar, head mast -->
    <geom class="prop" type="box" size="0.15 0.3 0.01" pos="{stand_x} 0 -{board_h_plus}"/>
    <!-- mast 24 cm behind the head: the 90 deg lens looks ~34 deg back past vertical, so a nearer mast shows at the
         bottom of the image. The deep shelf below hides the mast's lower part. -->
    <geom class="prop" type="capsule" fromto="{stand_x} 0 -{board_h} {stand_x} 0 {mast_z}" size="0.02"/>
    <geom class="prop" type="capsule" fromto="{stand_x} 0 {mast_z} {head_x} 0 {mast_z}" size="0.01"/>
    <!-- shelf: an 8 mm plate under the arm bases, 1 cm above the board. A bar behind the board's edge, and a pad under
         each base reaching 5.5 cm over the board, outside the towel (|y| > 0.16). These collide, like the real part -->
    <geom type="box" size="0.08 {shoulder} 0.004" pos="{shelf_x} 0 {shelf_z}" rgba=".35 .35 .38 1"/>
    <geom type="box" size="0.06 0.06 0.004" pos="-0.185 {arm_y} {shelf_z}" rgba=".35 .35 .38 1"/>
    <geom type="box" size="0.06 0.06 0.004" pos="-0.185 -{arm_y} {shelf_z}" rgba=".35 .35 .38 1"/>
    <!-- shortcut: a 1.5 cm ridge lifts one towel edge so the stock jaws can get under it.
         Picking cloth that lies fully flat is a separate open problem. -->
    <geom name="ridge" type="capsule" fromto="{ridge}" size="0.0075" rgba=".4 .4 .45 1"/>
    <!-- stereo head, locked: pan/tilt joints are held at 0 by position actuators.
         Head frame = camera frame: -z looks forward, +y up, +x right. Pose is set in build() from HEADS. -->
    <body name="head" mocap="false">
      <joint name="head_pan" type="hinge" axis="0 1 0" range="-1 1" damping="1"/>
      <geom type="box" size="0.06 0.02 0.02" rgba=".2 .2 .2 1" contype="0" conaffinity="0" mass="0.1"/>
      <body name="head_tilt">
        <joint name="head_tilt" type="hinge" axis="1 0 0" range="-0.8 0.8" damping="1"/>
        <geom type="sphere" size="0.01" contype="0" conaffinity="0" mass="0.05"/>
        <!-- 6.5 cm baseline, like human eyes -->
        <camera name="eye_left" pos="-0.0325 0 0" fovy="60"/>
        <camera name="eye_right" pos="0.0325 0 0" fovy="60"/>
      </body>
    </body>
    <flexcomp name="towel" type="grid" dim="2" count="{n} {n} 1" spacing="{sp} {sp} {sp}"
              pos="{towel_x} 0 0.02" radius="0.003" mass="0.05" rgba=".25 .45 .8 1">
      <contact selfcollide="{selfcollide}" passive="{passive}" condim="3" friction="{friction}"/>
      <elasticity young="{young}" poisson="{poisson}" thickness="{thickness}" elastic2d="both" damping="{damping}"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="head_pan" joint="head_pan" kp="20"/>
    <position name="head_tilt" joint="head_tilt" kp="20"/>
  </actuator>
</mujoco>
"""


# head presets: (eye position, point looked at), relative to the board top.
HEADS = {
    # person standing at the ironing board: eyes 50 cm above it, ~0.45 m behind the towel, looking ~48 deg down
    "human": ([-0.45, 0.0, 0.50], [TOWEL_X, 0.0, 0.0]),
    # one simple stand: head straight above the shoulder bar (same x as the arm bases), like a head between shoulders
    "aligned_low": ([ARM_X, 0.0, 0.35], [TOWEL_X, 0.0, 0.0]),
    "aligned_high": ([ARM_X, 0.0, 0.50], [TOWEL_X, 0.0, 0.0]),
    "overhead": ([TOWEL_X, 0.0, 0.75], [TOWEL_X, 0.0, 0.0]),  # SpeedFolding-style top-down view
    # egocentric, to match head-mounted human video (Aria/GoPro-like): eyes ~30 cm above and 12 cm in front of
    # the shoulders, wide lens. Matches the eye-to-hands geometry, not the eye-to-board height (see 0004).
    # Moved 7 cm forward on 2026-12-12 (towel visible 95% vs 94%, 89% vs 84% at the end; user decision).
    "ego": ([ARM_X + 0.12, 0.0, 0.30], [TOWEL_X, 0.0, 0.0]),
    "ego_v0": ([ARM_X + 0.05, 0.0, 0.30], [TOWEL_X, 0.0, 0.0]),  # head used for dataset towel_B_v0
}
HEAD_FOVY = {"ego": 90, "ego_v0": 90}  # vertical field of view in degrees; others use 60


DT = 0.002  # physics timestep, s
# cloth material: guessed, not measured. young/thickness/damping can be set from benchmark fits (see spike README).
CLOTH = {"young": 3e3, "poisson": 0.2, "thickness": 1.5e-3, "damping": 0.01}
ARM_MOD = None  # optional callback(arm MjSpec) before each arm is attached, e.g. replacement fingertips


def look_at_quat(eye, target):
    f = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    up = [0, 0, 1] if abs(f[2]) < 0.99 else [1, 0, 0]  # straight down: let image "up" be +x
    r = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
    u = np.cross(r, f)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([r, u, -f]).flatten())
    return q


def build(n=15, passive=True, selfcollide="auto", friction=0.8, head="ego", ridge="test"):
    spec = mujoco.MjSpec.from_string(WORLD.format(
        n=n, sp=TOWEL / (n - 1), passive=str(passive).lower(), selfcollide=selfcollide, friction=friction,
        board_h=BOARD_H, board_h_plus=BOARD_H - 0.01, stand_x=HEADS[head][0][0] - 0.24, head_x=HEADS[head][0][0] - 0.02, mast_z=HEADS[head][0][2] + 0.02, shelf_x=-0.27, shelf_z=ARM_Z - 0.006, arm_y=ARM_Y, shoulder=ARM_Y + 0.05,
        towel_x=TOWEL_X, ridge=RIDGES[ridge], dt=DT, **CLOTH))
    eye, target = HEADS[head]
    spec.body("head").pos, spec.body("head").quat = eye, look_at_quat(eye, target)
    for cam in ("eye_left", "eye_right"):
        spec.camera(cam).fovy = HEAD_FOVY.get(head, 60)
    # both arms face +x (away from the stand); "left" is on the head's left (+y)
    for prefix, y, yaw in [("left/", ARM_Y, 0), ("right/", -ARM_Y, 0)]:
        arm = mujoco.MjSpec.from_file(str(SO101))
        arm.meshdir = str(SO101.parent / "assets")
        for k in ("timestep", "integrator", "iterations", "ls_iterations"):  # parent's solver settings win
            setattr(arm.option, k, getattr(spec.option, k))
        # no wrist camera (decision 0004, user decision 2026-12-12): remove the whole mount (camera, mount part,
        # PCB, lens, collision boxes). Its collision boxes also hit the arm's own shoulder at some wrist rolls.
        arm.delete(arm.body("camera_mount"))
        if ARM_MOD is not None:
            ARM_MOD(arm)
        frame = spec.worldbody.add_frame(pos=[ARM_X, y, ARM_Z], quat=yaw_quat(yaw))
        frame.attach_body(arm.body("base"), prefix, "")
    m = spec.compile()
    d = mujoco.MjData(m)
    for prefix in ("left/", "right/"):  # compact rest pose: fingertip just above the base, out of the camera's way
        qadr, _, act, _ = arm_idx(m, prefix)
        d.qpos[qadr] = d.ctrl[act] = HOME
    mujoco.mj_forward(m, d)
    return m, d


HOME = [0.0, -1.74, 1.45, -1.65, 0.0]  # collision-free in the ironing-board scene (grid search): tip ~0.31 m above the base


def yaw_quat(deg):
    h = np.radians(deg) / 2
    return [np.cos(h), 0, 0, np.sin(h)]


def arm_idx(m, prefix):
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    jnt = [m.joint(prefix + j) for j in names]
    return (np.array([j.qposadr[0] for j in jnt]), np.array([j.dofadr[0] for j in jnt]),
            np.array([m.actuator(prefix + j).id for j in names]), m.actuator(prefix + "gripper").id)


def healthy(d):
    """No NaN/Inf, and no towel vertex inside the board slab. Cloth hanging over the board's edge is fine."""
    v = d.flexvert_xpos
    if not (np.isfinite(d.qacc).all() and np.isfinite(v).all()):
        return False
    inside = (np.abs(v[:, 0]) < 0.18) & (v[:, 1] > -0.6) & (v[:, 1] < 0.4) & (v[:, 2] < -0.005) & (v[:, 2] > -0.02)
    return not inside.any()


def cmd_speed():
    print(f"{'verts':>6} {'passive':>8} {'self':>5} {'realtime x':>10} {'healthy':>8}")
    for n in (10, 15, 20):
        for passive in (True, False):
            m, d = build(n, passive)
            mujoco.mj_forward(m, d)
            steps = int(1.0 / m.opt.timestep)  # 1 s of sim: the towel drops and settles
            t0 = time.perf_counter()
            for _ in range(steps):
                mujoco.mj_step(m, d)
            wall = time.perf_counter() - t0
            print(f"{n * n:>6} {str(passive):>8} {'auto':>5} {1.0 / wall:>10.2f} {str(healthy(d)):>8}")


def cmd_render():
    m, d = build(15)
    for _ in range(300):
        mujoco.mj_step(m, d)
    r = mujoco.Renderer(m, 240, 320)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # shadows cost ~3x on Iris Xe
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    OUT.mkdir(exist_ok=True)
    frames = 50
    t0 = time.perf_counter()
    for _ in range(frames):
        for cam in ("eye_left", "eye_right"):
            r.update_scene(d, camera=cam)
            img = r.render()
    per = (time.perf_counter() - t0) / frames
    print(f"stereo pair 320x240: {per * 1000:.1f} ms per pair -> max {1 / per:.0f} Hz")
    from PIL import Image  # noqa: PLC0415 - only needed here
    for cam in ("eye_left", "eye_right"):
        r.update_scene(d, camera=cam)
        Image.fromarray(r.render()).save(OUT / f"{cam}.png")
    r.update_scene(d)  # free camera overview
    Image.fromarray(r.render()).save(OUT / "overview.png")
    print(f"saved PNGs to {OUT}")


def ik(m, d, prefix, target, roll=0.0, restarts=20, seed=0):
    """Best of several random-start IK solves (single-start DLS gets stuck in local minima).
    Wrist roll is held at `roll`: with fingers pointing down it only sets the jaw closing direction."""
    qadr, _, _, _ = arm_idx(m, prefix)
    lo, hi = m.jnt_range[[m.joint(prefix + n).id for n in
                          ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]].T
    rng = np.random.default_rng(seed)
    best = (None, np.inf)
    # first try to point straight down; if that misses, let position win and accept up to MAX_TILT
    for w_down in (0.3, 0.03):
        for i in range(restarts):
            d.qpos[qadr] = HOME if i == 0 else rng.uniform(lo, hi)
            d.qpos[qadr[4]] = roll
            q, err = ik_once(m, d, prefix, target, lo, hi, w_down)
            if err < best[1]:
                best = (q, err)
            if err < 2e-3:
                return best
    return best


MAX_TILT = 30.0  # degrees from vertical the fingers may lean to reach far points (far towel corners need ~20)


def ik_once(m, d, prefix, target, lo, hi, w_down, iters=300):
    """Damped least squares on 4 arm joints: fingertip site at target, fingers pulled toward pointing down
    with weight w_down. Returns (q, position error); the error is inf if the fingers lean past MAX_TILT."""
    qadr, dadr, _, _ = arm_idx(m, prefix)
    site = m.site(prefix + "gripperframe").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        approach = d.site_xmat[site].reshape(3, 3)[:, 0]
        err = np.concatenate([target - d.site_xpos[site], w_down * np.cross(approach, [0, 0, -1])])
        if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 0.1 * w_down:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, dadr[:4]], w_down * jr[:, dadr[:4]]])  # wrist roll excluded, see ik()
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        d.qpos[qadr[:4]] = np.clip(d.qpos[qadr[:4]] + dq, lo[:4], hi[:4])
    mujoco.mj_kinematics(m, d)
    tilt = np.degrees(np.arccos(np.clip(-d.site_xmat[site].reshape(3, 3)[2, 0], -1, 1)))
    pos_err = float(np.linalg.norm(target - d.site_xpos[site]))
    return d.qpos[qadr].copy(), pos_err if tilt <= MAX_TILT else np.inf


def settle(m, d, steps=500):
    """Step with the arms holding their commands (the cloth settles); recorded like any other motion."""
    for _ in range(steps):
        mujoco.mj_step(m, d)
        if RECORD is not None:
            RECORD(m, d)


def move(m, d, prefix, q_goal, grip, seconds):
    return move_arms(m, d, {prefix: (q_goal, grip)}, seconds)


def move_arms(m, d, goals, seconds):
    """Interpolate each arm in `goals` ({prefix: (q_goal, grip)}) to its joint goal over 70% of `seconds`,
    then hold. Arms not in `goals` keep their current commands. Returns False if the sim goes unhealthy."""
    plan = []
    for prefix, (q_goal, grip) in goals.items():
        _, _, act, gact = arm_idx(m, prefix)
        plan.append((act, gact, d.ctrl[act].copy(), np.asarray(q_goal), grip))
    steps = int(seconds / m.opt.timestep)
    for i in range(steps):
        a = min(1.0, (i + 1) / (0.7 * steps))
        for act, gact, q0, q_goal, grip in plan:
            d.ctrl[act] = (1 - a) * q0 + a * q_goal
            d.ctrl[gact] = grip
        mujoco.mj_step(m, d)
        if RECORD is not None:
            RECORD(m, d)
        if STEREO is not None and i % 50 == 0:  # 10 Hz preview
            STEREO(d)
        if VIEWER is not None and i % 10 == 0:
            VIEWER.sync()
            time.sleep(10 * m.opt.timestep)  # roughly real time
        if not healthy(d):
            return False
    return True


def snapshot(m, d, name):
    from PIL import Image  # noqa: PLC0415
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.site_xpos[m.site("left/gripperframe").id]
    cam.distance, cam.azimuth, cam.elevation = 0.25, 0, -20
    r.update_scene(d, camera=cam)
    OUT.mkdir(exist_ok=True)
    Image.fromarray(r.render()).save(OUT / name)
    r.close()


def grasp_trial(passive, friction, x_target, save=False):
    """Pinch the towel crest nearest x_target with the left arm, lift 8 cm. Returns (rise_m, ik_err_m)."""
    open_, closed = 0.5, -0.17  # gripper joint: 55 mm tip gap open; fully closed (4 mm < 6 mm cloth thickness)
    m, d = build(15, passive, friction=friction)
    for _ in range(500):  # let the towel settle over the ridge
        mujoco.mj_step(m, d)
    v = d.flexvert_xpos
    crest = np.flatnonzero(v[:, 2] > 0.015)  # vertices lifted by the ridge
    k = int(crest[np.argmin(np.abs(v[crest, 0] - x_target))])
    edge = v[k].copy()
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = d.qpos
    at = edge + [0, 0, -0.010]  # tips straddle the crest (which runs along x), so jaws close along y
    roll = best_roll(m, scratch, "left/", at, axis=[0, 1, 0])
    q_above, e1 = ik(m, scratch, "left/", edge + [0, 0, 0.06], roll)
    q_at, e2 = ik(m, scratch, "left/", at, roll)
    q_up, e3 = ik(m, scratch, "left/", edge + [0, 0, 0.08], roll)
    ok = (move(m, d, "left/", q_above, open_, 1.0) and move(m, d, "left/", q_at, open_, 0.8)
          and move(m, d, "left/", q_at, closed, 0.6) and move(m, d, "left/", q_up, closed, 1.2))
    if save:
        snapshot(m, d, f"grasp_passive{passive}_f{friction}_x{x_target:.2f}.png")
    rise = d.flexvert_xpos[k, 2] - edge[2] if ok else float("nan")
    return rise, max(e1, e2, e3)


def cmd_grasp():
    xs = np.linspace(RIDGE_X[0] + 0.01, RIDGE_X[1] - 0.01, 5)  # grasp points along the crest, ~2.5 cm apart (grid is 2.1 cm)
    for passive in (True, False):
        for friction in (0.8, 1.5, 2.5):
            res = [grasp_trial(passive, friction, x) for x in xs]
            lifted = sum(r > 0.04 for r, _ in res)
            print(f"passive={passive!s:5} friction={friction}: lifted {lifted}/{len(xs)}  "
                  f"rises cm {[round(r * 100, 1) for r, _ in res]}  max IK err {max(e for _, e in res) * 1000:.0f} mm")


def best_roll(m, d, prefix, target, axis, signed=False):
    """Wrist roll whose jaw closing direction best matches `axis`, among rolls IK can reach.
    signed=True also fixes which side the moving jaw is on (fixed -> moving jaw points along +axis):
    the SO-101 jaws are not interchangeable, and in the fold only one side holds the cloth."""
    f, mv = m.geom(prefix + "fixed_jaw_sph_tip1").id, m.geom(prefix + "moving_jaw_sph_tip1").id
    best = (0.0, -1.0)
    for roll in np.linspace(-2.7, 2.8, 23):
        _, err = ik(m, d, prefix, target, roll, restarts=5)
        if err > 3e-3:
            continue
        mujoco.mj_kinematics(m, d)
        v = d.geom_xpos[mv] - d.geom_xpos[f]
        score = np.dot(v / np.linalg.norm(v), axis)
        score = score if signed else abs(score)
        if score > best[1]:
            best = (roll, score)
    return best[0]


VIEWER = None  # set by cmd_watch so move() can draw each step
STEREO = None  # set by cmd_watch(stereo=True): callback that shows both head cameras
RECORD = None  # set by record.py: callback(m, d) after every physics step


def cmd_view():
    import mujoco.viewer  # noqa: PLC0415
    m, d = build(15)
    mujoco.viewer.launch(m, d)  # blocks until the window closes


def stereo_window(m):
    """Callback that renders eye_left | eye_right side by side in an OpenCV window."""
    import cv2  # noqa: PLC0415 - only needed for the live window
    r = mujoco.Renderer(m, 240, 320)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    def show(d):
        eyes = []
        for cam in ("eye_left", "eye_right"):
            r.update_scene(d, camera=cam)
            eyes.append(r.render())
        cv2.imshow("stereo head: eye_left | eye_right", cv2.cvtColor(np.hstack(eyes), cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
    return show


def cmd_stereo():
    cmd_watch(stereo=True)


def cmd_watch(stereo=False):
    global VIEWER
    import mujoco.viewer  # noqa: PLC0415
    real_build = globals()["build"]

    def build_and_open(*a, **k):
        global VIEWER, STEREO
        m, d = real_build(*a, **k)
        VIEWER = mujoco.viewer.launch_passive(m, d)
        if stereo:
            STEREO = stereo_window(m)
        return m, d

    globals()["build"] = build_and_open
    rise, _ = grasp_trial(passive=True, friction=1.5, x_target=float(sys.argv[2]) if len(sys.argv) > 2 else sum(RIDGE_X) / 2)
    print(f"grasped vertex rose {rise * 100:.1f} cm. Close the viewer window to exit.")
    while VIEWER.is_running():
        time.sleep(0.1)


if __name__ == "__main__":
    cmds = {"speed": cmd_speed, "render": cmd_render, "grasp": cmd_grasp, "view": cmd_view, "watch": cmd_watch,
            "stereo": cmd_stereo}
    cmds[sys.argv[1] if len(sys.argv) > 1 else "speed"]()
