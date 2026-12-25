"""Cloth scene with the human-like arms (decision 0008): table, 60x60 cm garment, stand, stereo head, two arms.
The arms keep their detailed geometry for pictures; only the wrist, hand and jaws collide (with the cloth, the
table and each other), which is all the cloth task needs and keeps the sim fast.

Usage: arm_scene.py speed            ms per physics step while the garment settles
       arm_scene.py fold [size] [thick|thin] [round|nail] [video] [towel=dx,dy,yaw]   both arms fold it in half
       arm_scene.py grasp [x y [z_down]] [thick]   left arm pinches the flat garment at (x, y) and lifts 15 cm; frames -> out/
"""
import sys
import time

import mujoco
import numpy as np

import arm_design as A
import layout_test as LT
import towel as T

GARMENT = 0.60                    # square side, m
GX = A.SX + 0.05 + GARMENT / 2    # garment centre: near edge 5 cm in front of the shoulders
N = 31                            # vertices per side: 2 cm spacing
COLLIDE = ("wrist", "hand", "jaw_a", "jaw_b")
JOINTS = A.JOINTS
OPEN, CLOSED = 0.035, 0.0         # jaw slide (each jaw): 7 cm span open, touching closed
SPEED_LIMIT = np.radians([90, 90, 180, 135, 270, 270])  # deg/s per joint: belts slow the steppers (j1, j2)
# cloth presets, guessed (not measured): contact radius (collision thickness = 2x), bending thickness, mass of 60x60 cm
SHELL = True  # covered arm look for the cameras (arm_design.shell); the detailed parts stay for their mass
STIFF_JAWS = True  # stiff cloth-jaw contact; MuJoCo defaults let cloth points sink 2-5 mm into the jaws and stick (journal 2026-12-25)

MATERIALS = {
    "thin": {"radius": 0.002, "thickness": T.CLOTH["thickness"], "mass": 0.15},   # shirt-like
    "thick": {"radius": 0.003, "thickness": 0.004, "mass": 0.20},                 # bath towel: ~6 mm, ~550 g/m2
}
# head 5 cm in front of the shoulder bar, 20 cm above it, aimed at the 40 cm towel's centre: behind the bar it saw
# mostly the bar and shoulder motors. 65 deg lens: towel and both hands fill the view with room for placement noise
EYES = (A.EYE, [A.SX + 0.25, 0.0, 0.0])
FOVY = 65  # head cameras, vertical field of view (deg)


def set_garment(size):
    """Garment side in m (default 0.60); keeps the near edge 5 cm in front of the shoulders and 2 cm vertex spacing."""
    global GARMENT, GX, N
    GARMENT, GX, N = size, A.SX + 0.05 + size / 2, int(round(size / 0.02)) + 1


def build(n=None, material="thin", towel=(0.0, 0.0, 0.0)):
    """towel = (dx, dy, yaw_deg): the garment's offset from its home position and its rotation about z."""
    n = n or N
    mat = MATERIALS[material]
    world, tail = A.robot_xml()
    xml = f'''<mujoco model="arm_scene">
<compiler angle="degree" autolimits="true"/>
<option timestep="{T.DT}" integrator="discrete" solver="Newton" cone="elliptic" impratio="10" tolerance="1e-5" iterations="20"/>
<size memory="300M"/>
<visual><global offwidth="1280" offheight="960"/><headlight diffuse=".55 .55 .55" ambient=".35 .35 .35"/></visual>
<worldbody>
  <light pos="0.3 -0.5 1.6" dir="-0.2 0.3 -1" diffuse=".6 .6 .6"/>
  <geom type="plane" size="2 2 .1" pos="0 0 -0.75" rgba=".42 .4 .38 1" contype="0" conaffinity="0"/>
  <geom name="table" type="box" size=".5 .5 .02" pos="{A.SX + 0.47} 0 -0.02" rgba=".72 .58 .4 1" friction="0.9"/>
  <body name="eyes" pos="{" ".join(map(str, EYES[0]))}" quat="{" ".join(map(str, T.look_at_quat(*EYES)))}">
    <camera name="eye_left" pos="-0.0325 0 0" fovy="{FOVY}"/><camera name="eye_right" pos="0.0325 0 0" fovy="{FOVY}"/>
  </body>{world}
  <flexcomp name="garment" type="grid" dim="2" count="{n} {n} 1" spacing="{GARMENT / (n - 1)} {GARMENT / (n - 1)} 0.01"
            pos="{GX + towel[0]} {towel[1]} 0.01" euler="0 0 {towel[2]}" radius="{mat["radius"]}" mass="{mat["mass"]}" rgba=".25 .45 .8 1">
    <contact selfcollide="auto" condim="3" friction="0.8"/>
    <elasticity young="{T.CLOTH["young"]}" poisson="{T.CLOTH["poisson"]}" thickness="{mat["thickness"]}"
                elastic2d="both" damping="{T.CLOTH["damping"]}"/>
  </flexcomp>
</worldbody>{tail}
</mujoco>'''
    spec = mujoco.MjSpec.from_string(xml)
    for b in spec.bodies:  # only the hand end collides; the rest of the arm is for looks
        if b.name[:2] in ("L/", "R/", "Ls", "Rs") and b.name[2:] not in COLLIDE:
            for gm in b.geoms:
                gm.contype = gm.conaffinity = 0
        if STIFF_JAWS and b.name[2:] in ("jaw_a", "jaw_b"):  # cloth can't sink into the jaws: 4 ms (2 steps), hard impedance
            for gm in b.geoms:
                gm.solref, gm.solimp, gm.priority = [0.004, 1], [0.95, 0.99, 0.001, 0.5, 2], 1  # priority: jaw params win
    if SHELL:
        A.shell(spec)
    for gm in spec.worldbody.geoms:
        if gm.name in ("column", "bar", "head", "head_boom"):
            gm.contype = gm.conaffinity = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    for side in "LR":  # rest pose: arms hanging slightly forward, hands above the table, jaws open
        d.qpos[idx(m, side)[0]] = d.ctrl[idx(m, side)[2]] = np.radians([20, 5, 0, 60, -80, 0])
        d.ctrl[idx(m, side)[3]] = OPEN
    mujoco.mj_forward(m, d)
    return m, d


def idx(m, side):
    """qpos addresses, dof addresses, actuator ids of the 6 arm joints; the gripper actuator id."""
    jn = [m.joint(f"{side}/{j}") for j in JOINTS]
    return (np.array([j.qposadr[0] for j in jn]), np.array([j.dofadr[0] for j in jn]),
            np.array([m.actuator(f"{side}/{j}").id for j in JOINTS]), m.actuator(f"{side}/gripper").id)


_ARM = {}


def ik(target, q_now, side="L", roll=None, restarts=12, seed=0):
    """Joint angles (6) with the fingertip at target (world), fingers down; roll fixes wrist roll (jaw direction).
    Solved on an arm-only model; the right arm is the left's mirror image, so it solves the mirrored target."""
    if "m" not in _ARM:
        _ARM["m"] = mujoco.MjModel.from_xml_string(
            f'<mujoco><compiler angle="degree"/><worldbody><body pos="{A.SX} {A.SY} {A.H}">{A.arm("a")}</body>'
            '</worldbody></mujoco>')
        _ARM["d"] = mujoco.MjData(_ARM["m"])
    m, d = _ARM["m"], _ARM["d"]
    site = m.site("a/tip").id
    t = np.array(target, float) * ([1, -1, 1] if side == "R" else 1)
    lo, hi = m.jnt_range[:6, 0].copy(), m.jnt_range[:6, 1].copy()
    if roll is not None:
        lo[5] = hi[5] = roll
    rng = np.random.default_rng(seed)
    for k in range(restarts):
        q0 = np.clip(q_now if k == 0 else rng.uniform(lo, hi), lo, hi)
        q = LT.ik(m, d, site, t, np.array([0, 0, -1.0]), q0, iters=200)
        if q is not None:
            return q
    return None


def ik_aligned(target, q_now, side, u, tol=5.0):
    """ik() with the jaws closing along u (world xy): the fingers-down cone leaves the hand's heading free, so a fixed
    wrist roll doesn't fix it. Tries rolls around the best guess; returns q, or None if none reaches the target."""
    m, d = _ARM.get("m"), _ARM.get("d")
    uu = np.array([u[0], -u[1] if side == "R" else u[1]])  # the right arm is solved mirrored
    best, base = None, np.degrees(np.arctan2(uu[1], uu[0])) + 90
    base = (base + 90) % 180 - 90  # the jaws close along a line: roll r and r - 180 give the same line
    for off in (0, 8, -8, 16, -16, 30, -30):
        r = (base + off + 90) % 180 - 90  # wrap into the roll joint's -90..90
        q = ik(target, q_now, side, roll=np.radians(r))
        if q is None:
            continue
        m, d = _ARM["m"], _ARM["d"]
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        jid = m.joint("a/jaw_a").id
        ax = (d.xmat[m.jnt_bodyid[jid]].reshape(3, 3) @ m.jnt_axis[jid])[:2]
        err = np.degrees(np.arccos(min(1.0, abs(ax @ uu) / (np.linalg.norm(ax) + 1e-9))))
        if best is None or err < best[0]:
            best = (err, q)
        if err < tol:
            break
    return None if best is None else best[1]


def move(m, d, goals, seconds, record=None):
    """Move arms to joint goals {side: (q6, jaw)} with a smooth (cosine) speed profile, slowed so no joint
    exceeds SPEED_LIMIT. Returns False if the sim goes unhealthy."""
    plans = []
    for side, (q, jaw) in goals.items():
        qa, _, act, gact = idx(m, side)
        q0 = d.ctrl[act].copy()
        seconds = max(seconds, (np.abs(q - q0) / SPEED_LIMIT).max() * np.pi / 2)  # cosine peak = pi/2 x mean speed
        plans.append((act, gact, q0, np.asarray(q), d.ctrl[gact], jaw))
    steps = int(seconds / m.opt.timestep)
    for i in range(steps):
        a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / steps)
        for act, gact, q0, q1, j0, j1 in plans:
            d.ctrl[act] = q0 + a * (q1 - q0)
            d.ctrl[gact] = j0 + a * (j1 - j0)
        mujoco.mj_step(m, d)
        if record is not None:
            record(m, d, i)
        if not healthy(d):
            return False
    return True


def hold(m, d, seconds, record=None):
    for i in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if record is not None:
            record(m, d, i)


def why_unhealthy(m, d):
    v = d.flexvert_xpos
    if not np.isfinite(d.qacc).all() or not np.isfinite(v).all():
        return f"NaN/Inf at t={d.time:.2f} s"
    k = int(np.argmin(v[:, 2]))
    gact = m.actuator("L/gripper").id
    return (f"cloth vertex {k} at z {v[k, 2] * 1000:.1f} mm (x {v[k, 0]:.3f}, y {v[k, 1]:.3f}), t={d.time:.2f} s; "
            f"gripper load {d.actuator_force[gact]:.1f} N, jaw gap {2000 * d.qpos[m.joint('L/jaw_a').qposadr[0]]:.1f} mm, "
            f"tip z {d.site_xpos[m.site('L/tip').id][2] * 1000:.0f} mm")


def healthy(d):
    v = d.flexvert_xpos
    return bool(np.isfinite(d.qacc).all() and np.isfinite(v).all() and (v[:, 2] > -0.006).all())


def cmd_speed():
    m, d = build()
    print(f"{m.nflexvert} cloth vertices, {m.ngeom} geoms, {m.nv} dofs")
    mujoco.mj_step(m, d)
    t0 = time.perf_counter()
    for _ in range(250):
        mujoco.mj_step(m, d)
    dt = (time.perf_counter() - t0) / 250
    print(f"{dt * 1000:.1f} ms per step = {T.DT / dt:.2f}x real time, healthy {healthy(d)}")


def cmd_grasp(x=A.SX + 0.08, y=0.12, z_down=0.003, material="thin"):
    """Pinch-and-slide on flat cloth: open jaws down to the table, close (the cloth bunches between the pads), lift."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    m, d = build(material=material)
    hold(m, d, 0.6)  # garment settles flat
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [x, y, 0.05], 0.45, 150, -25
    frames = []

    def snap(label):
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 255))
        frames.append(np.asarray(im))

    qa, _, act, gact = idx(m, "L")
    snap("start")
    roll = np.radians(90)  # jaws close along x (toward / away from the robot)
    steps = [("above", 0.08, OPEN, 1.5), ("down to the table", z_down, OPEN, 1.0), ("close", z_down, CLOSED, 1.0),
             ("lift 15 cm", 0.15, CLOSED, 1.5)]
    q = d.ctrl[act].copy()
    t0 = time.perf_counter()
    for label, z, jaw, sec in steps:
        q_new = ik([x, y, z], q, "L", roll=roll)
        if q_new is None:
            print(f"IK failed at '{label}'")
            return
        q = q_new
        if not move(m, d, {"L": (q, jaw)}, sec):
            print(f"unhealthy during '{label}': {why_unhealthy(m, d)}")
            snap(f"{label} (unhealthy)")
            break
        hold(m, d, 0.3)
        snap(label)
    jaws = {m.body("L/jaw_a").id, m.body("L/jaw_b").id}
    touching = sum(1 for c in d.contact[:d.ncon] if max(c.flex) >= 0
                   and any(g >= 0 and m.geom_bodyid[g] in jaws for g in c.geom))
    print(f"gripper load {d.actuator_force[gact]:.1f} N, jaw gap {2 * d.qpos[m.joint('L/jaw_a').qposadr[0]] * 1000:.1f} mm, "
          f"{touching} cloth contacts on the jaws")
    tip = d.site_xpos[m.site("L/tip").id]
    v = d.flexvert_xpos
    lifted = (v[:, 2] > 0.05).sum()
    print(f"sim time {sum(s[3] + 0.3 for s in steps):.1f} s in {time.perf_counter() - t0:.0f} s wall; "
          f"tip at z {tip[2] * 100:.1f} cm; {lifted} of {len(v)} cloth vertices above 5 cm; "
          f"highest vertex {v[:, 2].max() * 100:.1f} cm")
    r.close()
    T.OUT.mkdir(exist_ok=True)
    out = T.OUT / f"arm_scene_grasp_{material}_z{z_down * 1000:.0f}{'_nail' if A.FINGERS == 'nail' else ''}.png"
    Image.fromarray(np.hstack(frames)).save(out)
    print("saved", out)


def towel_frame(v, yaw):
    """Grid rows of the garment from vertex positions: (near row, far row) each sorted left (+y) to right, the fold
    direction u (near -> far) and the left direction w, from the garment's own axes (yaw in degrees)."""
    c = v.mean(axis=0)
    u = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
    w = np.array([-u[1], u[0], 0.0])
    lu, lw = (v - c) @ u, (v - c) @ w
    near, far = np.where(lu < lu.min() + 0.005)[0], np.where(lu > lu.max() - 0.005)[0]
    return near[np.argsort(-lw[near])], far[np.argsort(-lw[far])], u, w


def fold_steps(v, yaw, lift=0.15):
    """Corner carry (the only fold the arm can reach on a 40 cm towel): each hand pinches its near corner 3 cm in
    and 2 cm from the side, carries it over the fold line and sets it 3 cm past the far corner (the hammock and the
    bunched pinch shorten the carried half), lets go 3 cm up and slides off. Returns [(label, {side: xyz}, jaw, s)]."""
    near, far, u, w = towel_frame(v, yaw)
    pts = {}
    for side, k, inward in (("L", 0, -w), ("R", -1, w)):
        nc, fc = v[near[k]], v[far[k]]
        g, place = nc + 0.03 * u + 0.02 * inward, fc + 0.03 * u + 0.02 * inward
        pts[side] = (g, (nc + fc) / 2 + 0.02 * inward, place)
    at = lambda i, z, du=0.0: {s: np.array([*(p[i] + du * u)[:2], z]) for s, p in pts.items()}  # noqa: E731
    return [("above", at(0, 0.08), OPEN, 1.5), ("down", at(0, 0.003), OPEN, 1.0), ("pinch", at(0, 0.003), CLOSED, 1.0),
            ("lift", at(0, 0.10), CLOSED, 1.0), ("over the fold line", at(1, lift), CLOSED, 1.5),
            ("onto the far edge", at(2, 0.04), CLOSED, 1.5), ("lower", at(2, 0.03), CLOSED, 0.8),
            ("release", at(2, 0.03), OPEN, 0.8), ("slide off the edge", at(2, 0.03, 0.02), OPEN, 1.0),
            ("hands up", at(2, 0.12, 0.02), OPEN, 1.0)]


FOLD_OK, DRIFT_OK, FOLDED = 0.03, 0.03, 0.08  # m: success = fold_err and drift under 3 cm; "folded" = fold_err < 8 cm


def fold_pairs(v0, yaw):
    """Every point of the near half and its mirror partner across the fold line (SoftGym's ClothFold measure),
    from the settled towel: (near idx, partner idx, far-half idx). Points on the fold line pair with nobody."""
    near, far, u, w = towel_frame(v0, yaw)
    lu, lw = v0 @ u, v0 @ w
    mid = (lu[near].mean() + lu[far].mean()) / 2
    a, b = np.where(lu < mid - 0.005)[0], np.where(lu > mid + 0.005)[0]
    mirror = np.stack([2 * mid - lu[a], lw[a]], axis=1)
    partner = b[np.argmin(np.linalg.norm(mirror[:, None] - np.stack([lu[b], lw[b]], axis=1)[None], axis=2), axis=1)]
    return a, partner, b


def fold_score(v0, v, yaw):
    """fold_err: mean xy gap between each near-half point and its mirror partner (0 = a perfect fold in half).
    drift: mean xy slide of the far half, which should stay put. Success: both under 3 cm. corner_err and depth
    are kept for older labels."""
    a, partner, b = fold_pairs(v0, yaw)
    fold_err = float(np.linalg.norm(v[a, :2] - v[partner, :2], axis=1).mean())
    drift = float(np.linalg.norm(v[b, :2] - v0[b, :2], axis=1).mean())
    near, far, u, _ = towel_frame(v0, yaw)
    corner_err = float(np.linalg.norm(v[near[[0, -1]], :2] - v[far[[0, -1]], :2], axis=1).mean())
    return {"fold_err_cm": fold_err * 100, "drift_cm": drift * 100, "corner_err_cm": corner_err * 100,
            "depth_cm": float(np.ptp(v @ u)) * 100, "folded": fold_err < FOLDED,
            "success": fold_err < FOLD_OK and drift < DRIFT_OK}


def fold_episode(m, d, yaw=0.0, record=None, on_step=None):
    """Fold the settled garment in half with both arms. record(m, d, i) runs after every physics step, on_step(label)
    after each waypoint. Returns the score, or {"ok": False, "reason": ...} if a waypoint is out of reach."""
    v0 = d.flexvert_xpos.copy()
    u = towel_frame(v0, yaw)[2]
    q = {s: d.ctrl[idx(m, s)[2]].copy() for s in "LR"}
    released = False
    for label, targets, jaw, sec in fold_steps(v0, yaw):
        for s, t in targets.items():
            q_new = ik_aligned(t, q[s], s, u)
            if q_new is None:
                return {"ok": False, "reason": f"IK failed at '{label}' ({s} arm, {np.round(t, 2)})"}
            q[s] = q_new
        if not move(m, d, {s: (q[s], jaw) for s in "LR"}, sec, record):
            reason = f"unhealthy during '{label}': {why_unhealthy(m, d)}"
            if released and np.isfinite(d.flexvert_xpos).all():  # a dip after letting go: the fold is done, score it
                return {"ok": True, "note": reason, **fold_score(v0, d.flexvert_xpos, yaw)}
            return {"ok": False, "reason": reason}
        released = released or jaw == OPEN and label == "release"
        hold(m, d, 0.3, record)
        if on_step:
            on_step(label)
    hold(m, d, 1.0, record)
    return {"ok": True, **fold_score(v0, d.flexvert_xpos, yaw)}


def cmd_fold(material="thick", video=False, towel=(0.0, 0.0, 0.0)):
    """One fold, with a snapshot per waypoint (and an overview + hand close-ups mp4 with video) in out/."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    m, d = build(material=material, towel=towel)
    hold(m, d, 0.6)
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [GX, 0, 0.08], 0.5 + GARMENT, 150, -35
    frames = []

    def snap(label):
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 255))
        frames.append(np.asarray(im))

    rec = None
    name = f"arm_scene_fold_{GARMENT * 100:.0f}_{material}{'' if A.FINGERS == 'flat' else '_' + A.FINGERS}"
    if video:  # 30 fps mp4: overview + a close-up on each hand
        import av  # noqa: PLC0415
        box = av.open(str(T.OUT / f"{name}.mp4"), "w")
        stream = box.add_stream("h264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1440, 360, "yuv420p"
        close = [mujoco.MjvCamera() for _ in "LR"]
        every = round(1 / 30 / m.opt.timestep)

        def rec(m, d, i):
            if round(d.time / m.opt.timestep) % every:
                return
            views = []
            r.update_scene(d, camera=cam)
            views.append(r.render())
            for c, side in zip(close, "LR"):
                c.lookat[:] = d.site_xpos[m.site(f"{side}/tip").id]
                c.distance, c.azimuth, c.elevation = 0.25, 150 if side == "L" else 210, -20
                r.update_scene(d, camera=c)
                views.append(r.render())
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.hstack(views), format="rgb24")))

    snap("start")
    t0 = time.perf_counter()
    res = fold_episode(m, d, towel[2], rec, snap)
    if video:
        box.mux(stream.encode())
        box.close()
    print(f"{GARMENT * 100:.0f} cm {material}, towel {towel}: {time.perf_counter() - t0:.0f} s wall; {res}")
    snap("final")
    r.close()
    frames += [np.zeros_like(frames[0])] * (-len(frames) % 4)
    Image.fromarray(np.vstack([np.hstack(frames[i:i + 4]) for i in range(0, len(frames), 4)])).save(T.OUT / f"{name}.png")
    print("saved", T.OUT / f"{name}.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if cmd == "speed":
        cmd_speed()
    elif cmd == "fold":  # fold [size_m] [thick|thin] [round|nail] [video] [towel=dx,dy,yaw]
        A.FINGERS = next((a for a in sys.argv[2:] if a in ("round", "nail")), A.FINGERS)
        sizes = [float(a) for a in sys.argv[2:] if a.replace(".", "").isdigit()]
        if sizes:
            set_garment(sizes[0])
        pose = next((tuple(map(float, a[6:].split(","))) for a in sys.argv[2:] if a.startswith("towel=")), (0, 0, 0))
        cmd_fold(next((a for a in sys.argv[2:] if a in MATERIALS), "thick"), "video" in sys.argv, pose)
    elif cmd == "grasp":  # grasp [x y [z_down]] [thin|thick] [nail]
        if "nail" in sys.argv:
            A.FINGERS = "nail"
        nums = [float(a) for a in sys.argv[2:] if a not in MATERIALS and a != "nail"]
        cmd_grasp(*nums, material=next((a for a in sys.argv[2:] if a in MATERIALS), "thin"))
