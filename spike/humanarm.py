"""Custom human-like arms hanging from a shoulder bar (like a person at the board), as parametric MuJoCo models.
H5: shoulder turn + swing forward, elbow, wrist bend, wrist roll (5 joints, like the SO-101).
H6: shoulder swing forward + sideways + upper-arm twist, elbow, wrist bend, wrist roll (6 joints, like a person).
Motors sit at the shoulder and drive the elbow by belt, so the links carry only tubes, the elbow pulley and the hand.
Usage: humanarm.py            sweep shoulder height x link length, print reach / lift / torque
       humanarm.py render CFG H L [CFG H L ...]   pictures with a 60 cm garment -> out/humanarm_design.png"""
import itertools
import sys

import mujoco
import numpy as np

import layout_test as LT
import towel as T

SX, SY = -0.22, 0.20  # shoulders: 2 cm behind the board's edge, 40 cm apart (a person's shoulder width)
TIP = 0.12            # wrist bend axis to fingertips (short parallel gripper)
HAND_KG = 0.25        # wrist bend + roll servos, gripper servo, jaws, wrist camera
TUBE_KG_M = 0.15      # twin carbon tubes + printed brackets, per metre of link
SERVO_OK_NM = 0.97    # STS3215 12 V: 30 kg.cm stall; a third of it for holding all day without overheating


def arm_xml(cfg, L1, L2, name, mirror=False):
    s = -1 if mirror else 1  # mirrored right arm: the same joint angles give the mirror pose
    shoulder = {"H5": [("sh_pan", f"0 0 {s}", "-90 90"), ("sh_flex", "0 -1 0", "-90 150")],
                "H6": [("sh_flex", "0 -1 0", "-90 150"), ("sh_abd", f"{s} 0 0", "-30 90"),
                       ("sh_rot", f"0 0 {s}", "-90 90")]}[cfg]
    white, dark, orange = 'rgba=".92 .92 .9 1"', 'rgba=".2 .2 .22 1"', 'rgba="1 .45 .1 1"'
    xml = ""
    for i, (j, axis, rng) in enumerate(shoulder):  # joint bodies; the first holds the shoulder housing
        geom = (f'<geom type="box" size=".035 .035 .035" mass=".01" {white}/>' if i == 0 else
                '<geom type="sphere" size=".001" mass=".001" contype="0" conaffinity="0"/>')
        xml += f'<body name="{name}/{j}"><joint name="{name}/{j}" axis="{axis}" range="{rng}"/>{geom}'
    tube = lambda L: f'<geom type="capsule" fromto="0 0 0 0 0 {-L}" size=".014" mass="{TUBE_KG_M * L}" {white}/>'  # noqa: E731
    xml += f'''{tube(L1)}
      <body name="{name}/forearm" pos="0 0 {-L1}"><joint name="{name}/elbow" axis="0 -1 0" range="0 150"/>
        <geom type="sphere" size=".022" mass=".04" {dark}/>{tube(L2)}
        <body name="{name}/wrist" pos="0 0 {-L2}"><joint name="{name}/wrist_flex" axis="0 -1 0" range="-100 100"/>
          <geom type="sphere" size=".018" mass=".001" {dark}/>
          <body name="{name}/hand"><joint name="{name}/wrist_roll" axis="0 0 {s}" range="-180 180"/>
            <geom type="box" size=".022 .035 .03" pos="0 0 -.04" mass="{HAND_KG}" {white}/>
            <geom type="box" size=".005 .008 .03" pos="0 .016 -.09" mass=".001" {orange}/>
            <geom type="box" size=".005 .008 .03" pos="0 -.016 -.09" mass=".001" {orange}/>
            <site name="{name}/tip" pos="0 0 {-TIP}" xyaxes="0 0 -1 0 1 0" size=".005"/>
          </body></body></body>'''
    return xml + "</body>" * len(shoulder)


def arm_model(cfg, L1, L2):
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="degree"/><worldbody>{arm_xml(cfg, L1, L2, "a")}</worldbody></mujoco>')


def evaluate(cfg, H, L, rng):
    m = arm_model(cfg, L, L)
    nj = m.njnt
    cov, near, far = LT.coverage(m, m.site("a/tip").id, np.array([SX, SY, H]), np.eye(3), rng, nj)
    # worst holding torque over random poses (gravity -z): shoulder joints, and the elbow
    d = mujoco.MjData(m)
    sh = [m.joint(i).dofadr[0] for i in range(nj) if m.joint(i).name.startswith("a/sh_")]
    el = m.joint("a/elbow").dofadr[0]
    t_sh = t_el = 0
    for q in rng.uniform(m.jnt_range[:, 0], m.jnt_range[:, 1], size=(20_000, nj)):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        t_sh, t_el = max(t_sh, np.abs(d.qfrc_bias[sh]).max()), max(t_el, abs(d.qfrc_bias[el]))
    return cov, near, far, t_sh, t_el


def pose(m, target, rng):
    """IK pose with the fingertip pointing down at target (arm frame); z 'max' = the highest over (x, y)."""
    d, site, down = mujoco.MjData(m), m.site("a/tip").id, np.array([0, 0, -1.0])
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
    zs = [target[2]] if target[2] != "max" else np.arange(0.8, -0.6, -0.02)
    for z in zs:
        for _ in range(12):
            q = LT.ik(m, d, site, np.array([target[0], target[1], z]), down, rng.uniform(lo, hi))
            if q is not None:
                return q
    return None


GARMENT = 0.60  # side of the square garment in the pictures, near edge 5 cm in front of the shoulders


def render(designs):
    from PIL import Image, ImageDraw  # noqa: PLC0415
    rng = np.random.default_rng(1)
    gx = SX + 0.05 + GARMENT / 2
    targets = {"reach far corner": (gx + GARMENT / 2 - .03, GARMENT / 2 - .03, 0.01), "lift near edge": (SX + .08, .15, "max")}
    rows = []
    for cfg, H, L in designs:
        m1 = arm_model(cfg, L, L)
        nj = m1.njnt
        scene = f'''<mujoco><compiler angle="degree"/>
          <visual><headlight diffuse=".5 .5 .5" ambient=".35 .35 .35"/></visual>
          <worldbody><light pos="0 0 2" dir="0 0 -1" diffuse=".6 .6 .6"/>
            <geom type="plane" size="3 3 .1" pos="0 0 -.75" rgba=".5 .45 .4 1"/>
            <geom type="box" size=".5 .5 .02" pos="{SX + .52} 0 -.02" rgba=".75 .6 .4 1"/>
            <geom type="box" size="{GARMENT / 2} {GARMENT / 2} .002" pos="{gx} 0 .002" rgba=".2 .4 .8 1"/>
            <geom type="capsule" fromto="{SX - .06} 0 -.75 {SX - .06} 0 {H + .2}" size=".025" rgba=".9 .9 .9 1"/>
            <geom type="box" size=".03 {SY + .03} .02" pos="{SX - .03} 0 {H + .04}" rgba=".6 .6 .62 1"/>
            <geom type="box" size=".03 .08 .025" pos="{SX - .02} 0 {H + .22}" rgba=".15 .15 .17 1"/>
            <body pos="{SX} {SY} {H}">{arm_xml(cfg, L, L, "L")}</body>
            <body pos="{SX} {-SY} {H}">{arm_xml(cfg, L, L, "R", mirror=True)}</body>
          </worldbody></mujoco>'''
        m = mujoco.MjModel.from_xml_string(scene)
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.02, 0, 0.15]
        cam.distance, cam.azimuth, cam.elevation = 1.9, 135, -20
        tiles = []
        for label, (x, y, z) in targets.items():
            q = pose(m1, (x - SX, y - SY, z if z == "max" else z - H), rng)
            d.qpos[:] = 0
            if q is not None:
                d.qpos[:nj], d.qpos[nj:2 * nj] = q, q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            im = Image.fromarray(r.render())
            ImageDraw.Draw(im).text((8, 8), f"{cfg}: shoulders {H * 100:.0f} cm up, links {L * 100:.0f} cm - {label}"
                                    + ("" if q is not None else " (NOT REACHABLE)"), fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        r.close()
        rows.append(np.hstack(tiles))
    T.OUT.mkdir(exist_ok=True)
    out = T.OUT / "humanarm_design.png"
    Image.fromarray(np.vstack(rows)).save(out)
    print("saved", out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["render"]:
        a = sys.argv[2:]
        render([(a[i], float(a[i + 1]), float(a[i + 2])) for i in range(0, len(a), 3)])
        sys.exit()
    from multiprocessing import Pool
    designs = list(itertools.product(("H5", "H6"), (0.35, 0.45, 0.55), (0.20, 0.25, 0.30)))
    with Pool(4) as pool:
        results = pool.starmap(evaluate, [(*dsg, np.random.default_rng(0)) for dsg in designs])
    print(f"{'arm':>3} {'shoulders':>9} {'links':>6} | {'reached':>7} {'lift near':>9} {'lift far':>8} | "
          f"{'shoulder':>8} {'elbow':>6} | belt needed (STS3215 12 V)")
    for (cfg, H, L), (cov, near, far, t_sh, t_el) in zip(designs, results):
        print(f"{cfg:>3} {H * 100:6.0f} cm {L * 100:3.0f} cm | {cov * 100:6.0f}% {near * 100:6.0f} cm {far * 100:5.0f} cm | "
              f"{t_sh:5.2f} Nm {t_el:4.2f} Nm | shoulder {t_sh / SERVO_OK_NM:.1f}:1, elbow {t_el / SERVO_OK_NM:.1f}:1")
