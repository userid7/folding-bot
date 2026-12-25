"""Cloth scene with the human-like arms (decision 0008): table, 60x60 cm garment, stand, stereo head, two arms.
The arms keep their detailed geometry for pictures; only the wrist, hand and jaws collide (with the cloth, the
table and each other), which is all the cloth task needs and keeps the sim fast.

Usage: arm_scene.py speed            ms per physics step while the garment settles
       arm_scene.py fold [size] [thick|thin] [carry|middle] [video]   both hands fold the garment in half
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
STIFF_JAWS = True  # stiff cloth-jaw contact; MuJoCo defaults let cloth points sink 2-5 mm into the jaws and stick (journal 2026-12-25)

MATERIALS = {
    "thin": {"radius": 0.002, "thickness": T.CLOTH["thickness"], "mass": 0.15},   # shirt-like
    "thick": {"radius": 0.003, "thickness": 0.004, "mass": 0.20},                 # bath towel: ~6 mm, ~550 g/m2
}
EYES = ([A.SX - 0.08, 0.0, A.H + 0.24], [GX, 0.0, 0.0])  # head on the column top, looking at the garment centre


def set_garment(size):
    """Garment side in m (default 0.60); keeps the near edge 5 cm in front of the shoulders and 2 cm vertex spacing."""
    global GARMENT, GX, N
    GARMENT, GX, N = size, A.SX + 0.05 + size / 2, int(round(size / 0.02)) + 1


def build(n=None, material="thin"):
    n = n or N
    mat = MATERIALS[material]
    world, tail = A.robot_xml()
    xml = f'''<mujoco model="arm_scene">
<compiler angle="degree" autolimits="true"/>
<option timestep="{T.DT}" integrator="discrete" solver="Newton" cone="elliptic" impratio="10"/>
<size memory="300M"/>
<visual><global offwidth="1280" offheight="960"/><headlight diffuse=".55 .55 .55" ambient=".35 .35 .35"/></visual>
<worldbody>
  <light pos="0.3 -0.5 1.6" dir="-0.2 0.3 -1" diffuse=".6 .6 .6"/>
  <geom type="plane" size="2 2 .1" pos="0 0 -0.75" rgba=".42 .4 .38 1" contype="0" conaffinity="0"/>
  <geom name="table" type="box" size=".5 .5 .02" pos="{A.SX + 0.52} 0 -0.02" rgba=".72 .58 .4 1" friction="0.9"/>
  <body name="eyes" pos="{" ".join(map(str, EYES[0]))}" quat="{" ".join(map(str, T.look_at_quat(*EYES)))}">
    <camera name="eye_left" pos="-0.0325 0 0" fovy="90"/><camera name="eye_right" pos="0.0325 0 0" fovy="90"/>
  </body>{world}
  <flexcomp name="garment" type="grid" dim="2" count="{n} {n} 1" spacing="{GARMENT / (n - 1)} {GARMENT / (n - 1)} 0.01"
            pos="{GX} 0 0.01" radius="{mat["radius"]}" mass="{mat["mass"]}" rgba=".25 .45 .8 1">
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
    for gm in spec.worldbody.geoms:
        if gm.name in ("column", "bar", "head"):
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


def fold_steps(strategy, y, lift):
    """Waypoints (label, x, y, z, jaw, seconds) for the left hand; the right hand mirrors y.
    carry: pinch the near edge 3 cm in, carry it over the fold line onto the far edge (mirror point).
    middle: pinch the fold line, lift until both halves hang, lay them down moving toward the robot."""
    near = GX - GARMENT / 2
    if strategy == "carry":
        g, place = near + 0.03, GX + GARMENT / 2 + 0.03  # overshoot: the hammock and bunching shorten the carried half
        return [("above", g, y, 0.08, OPEN, 1.5), ("down", g, y, 0.003, OPEN, 1.0), ("pinch", g, y, 0.003, CLOSED, 1.0),
                ("lift", g, y, 0.10, CLOSED, 1.0), ("over the fold line", GX, y, lift, CLOSED, 1.5),
                ("onto the far edge", place, y, 0.04, CLOSED, 1.5), ("lower", place, y, 0.03, CLOSED, 0.8),
                ("release", place, y, 0.03, OPEN, 0.8), ("slide off the edge", place + 0.03, y, 0.03, OPEN, 1.0),
                ("hands up", place + 0.03, y, 0.12, OPEN, 1.0)]
    return [("above", GX, y, 0.08, OPEN, 1.5), ("down", GX, y, 0.003, OPEN, 1.0), ("pinch", GX, y, 0.003, CLOSED, 1.0),
            ("lift", GX, y, lift, CLOSED, 2.0), ("back + lower", GX - 0.18, y, 0.18, CLOSED, 1.5),
            ("lay down", GX - 0.25, y, 0.01, CLOSED, 1.5), ("release", GX - 0.25, y, 0.01, OPEN, 0.8),
            ("hands up", GX - 0.25, y, 0.12, OPEN, 1.0)]


def cmd_fold(material="thick", strategy="carry", video=False):
    """Both hands fold the garment in half (see fold_steps); prints the fold score, saves frames to out/."""
    from PIL import Image, ImageDraw  # noqa: PLC0415
    m, d = build(material=material)
    hold(m, d, 0.6)
    v0 = d.flexvert_xpos.copy()
    near, far = np.where(v0[:, 0] < v0[:, 0].min() + 0.005)[0], np.where(v0[:, 0] > v0[:, 0].max() - 0.005)[0]
    near, far = near[np.argsort(v0[near, 1])], far[np.argsort(v0[far, 1])]  # paired by y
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
    if video:  # 30 fps mp4: overview + a close-up on each hand
        import av  # noqa: PLC0415
        vpath = T.OUT / f"arm_scene_fold_{GARMENT * 100:.0f}_{material}_{strategy}.mp4"
        box = av.open(str(vpath), "w")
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

    y = GARMENT / 2 - 0.02  # 2 cm in from the corners
    steps = fold_steps(strategy, y, 0.15 if strategy == "carry" else 0.30)
    roll = np.radians(90)
    snap("start")
    q = {s: d.ctrl[idx(m, s)[2]].copy() for s in "LR"}
    t0 = time.perf_counter()
    for label, x, yy, z, jaw, sec in steps:
        for s, sy in (("L", yy), ("R", -yy)):
            q_new = ik([x, sy, z], q[s], s, roll=roll)
            if q_new is None:
                print(f"IK failed at '{label}' ({s} arm, x {x:.2f} z {z:.2f})")
                return
            q[s] = q_new
        if not move(m, d, {s: (q[s], jaw) for s in "LR"}, sec, rec):
            print(f"unhealthy during '{label}': {why_unhealthy(m, d)}")
            snap(f"{label} (unhealthy)")
            break
        hold(m, d, 0.3, rec)
        snap(label)
        if label.startswith("release"):  # which jaw parts still touch cloth with the jaws open, and how deep
            hits = {}
            for c in d.contact[:d.ncon]:
                g = [x for x in c.geom if x >= 0]
                if max(c.flex) >= 0 and g and m.body(m.geom_bodyid[g[0]]).name.split("/")[-1] in ("jaw_a", "jaw_b", "hand"):
                    k = f"{m.body(m.geom_bodyid[g[0]]).name} geom {g[0] - m.body_geomadr[m.geom_bodyid[g[0]]]}"
                    n, dmin = hits.get(k, (0, 1.0))
                    hits[k] = (n + 1, min(dmin, c.dist))
            for k, (n, dmin) in sorted(hits.items()):
                print(f"    cloth on {k}: {n} contacts, deepest {dmin * 1000:+.1f} mm")
        v = d.flexvert_xpos
        print(f"  {label:20s} depth {(v[:, 0].max() - v[:, 0].min()) * 100:3.0f} cm, edge gap "
              f"{np.linalg.norm(v[near, :2] - v[far, :2], axis=1).mean() * 100:4.1f} cm, jaw gap "
              f"{2000 * d.qpos[m.joint('L/jaw_a').qposadr[0]]:.0f} mm", flush=True)
    hold(m, d, 1.0, rec)
    if video:
        box.mux(stream.encode())
        box.close()
        print("saved", vpath)
    v = d.flexvert_xpos
    edge_gap = np.linalg.norm(v[near, :2] - v[far, :2], axis=1).mean()
    corner_err = np.linalg.norm(v[near[[0, -1]], :2] - v[far[[0, -1]], :2], axis=1).mean()  # fold.score's measure
    depth = v[:, 0].max() - v[:, 0].min()
    folded = depth < 0.6 * GARMENT
    print(f"{GARMENT * 100:.0f} cm {material}, {strategy}: sim {sum(s[5] + 0.3 for s in steps) + 1.6:.0f} s in "
          f"{time.perf_counter() - t0:.0f} s wall; depth {depth * 100:.0f} cm (flat {GARMENT * 100:.0f}), "
          f"corner err {corner_err * 100:.1f} cm, whole-edge gap {edge_gap * 100:.1f} cm -> "
          f"{'SUCCESS' if folded and corner_err < 0.03 else 'folded' if folded else 'not folded'}")
    snap("final")
    r.close()
    out = T.OUT / (f"arm_scene_fold_{GARMENT * 100:.0f}_{material}_{strategy}{'' if A.FINGERS == 'flat' else '_' + A.FINGERS}"
                   ".png")
    frames += [np.zeros_like(frames[0])] * (-len(frames) % 4)
    Image.fromarray(np.vstack([np.hstack(frames[i:i + 4]) for i in range(0, len(frames), 4)])).save(out)
    print("saved", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if cmd == "speed":
        cmd_speed()
    elif cmd == "fold":  # fold [size_m] [thick|thin] [carry|middle] [round|nail] [video]
        A.FINGERS = next((a for a in sys.argv[2:] if a in ("round", "nail")), A.FINGERS)
        sizes = [float(a) for a in sys.argv[2:] if a.replace(".", "").isdigit()]
        if sizes:
            set_garment(sizes[0])
        cmd_fold(next((a for a in sys.argv[2:] if a in MATERIALS), "thick"),
                 next((a for a in sys.argv[2:] if a in ("carry", "middle")), "carry"), "video" in sys.argv)
    elif cmd == "grasp":  # grasp [x y [z_down]] [thin|thick] [nail]
        if "nail" in sys.argv:
            A.FINGERS = "nail"
        nums = [float(a) for a in sys.argv[2:] if a not in MATERIALS and a != "nail"]
        cmd_grasp(*nums, material=next((a for a in sys.argv[2:] if a in MATERIALS), "thin"))
