"""Detailed layout of the human-like arm (decision 2026-12-25) from real part sizes, as MuJoCo geometry.
Not CAD: it fixes the layout, clearances and masses; printable parts come later from a CAD tool.

Each arm: 6 joints in a person's order + parallel gripper.
  j1 shoulder forward/back  NEMA17 on the shoulder bar, two GT2 belt stages 20T -> 60T, 20T -> 100T (15:1)
  j2 shoulder sideways      NEMA17 on the j1 yoke, the same two stages (15:1)
  j3 upper-arm twist        STS3215 servo, direct
  j4 elbow                  STS3215 at the top of the upper arm, GT2 belt 20T -> 40T (2:1: 145 deg = 290 deg of servo)
  j5 wrist bend, j6 wrist roll, gripper: STS3215 servos
Usage: arm_design.py           mass, torque and collision report; renders out/arm_design_*.png; writes models/arm_design.xml
View:  python -m mujoco.viewer --mjcf=spike/models/arm_design.xml   (Control panel sliders move the joints)"""
import itertools
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
SX, SY, H = -0.22, 0.20, 0.55  # shoulder (j1 axis) in the world: 40 cm apart, 55 cm above the table
EYE = [SX + 0.05, 0.0, H + 0.20]  # stereo head centre: 5 cm in front of the shoulder bar, 20 cm above it
L1, L2 = 0.30, 0.30            # j1 axis -> elbow axis, elbow axis -> wrist-bend axis

# colours by part type
PRINT, NEMA, SERVO, ALU, BELT, CARBON, PCB, PAD = (
    '".93 .93 .9 1"', '".45 .47 .5 1"', '".08 .1 .14 1"', '".78 .8 .83 1"', '".05 .05 .05 1"', '".15 .15 .16 1"',
    '".1 .5 .2 1"', '"1 .45 .1 1"')

# part sizes (m) and masses (kg)
NEMA17 = (0.0212, 0.020, 0.0212), 0.28   # 42.3 x 40 x 42.3 mm body (axis along the middle number), 0.45 N.m holding
STS = (0.0124, 0.0226, 0.0175), 0.055    # 24.7 x 45.2 x 35 mm, horn on the 35 mm face, near one end of the 45 mm
R20, R40, R60, R100 = 0.0065, 0.0127, 0.019, 0.0318   # GT2 pulley pitch radii: 20, 40, 60, 100 teeth
TUBE, TUBE_KG_M = (0.010, 0.005), 0.16   # 20 x 10 mm aluminium rectangular tube, 1 mm wall (half sizes: x, y)
NEMA_NM, SERVO_NM = 0.45, 2.9            # stepper holding torque; STS3215 12 V stall torque


def g(kind, rgba, mass=0.0, collide=True, **kw):
    """One geom. Visual-only parts (belts, boards) don't collide; mass 0 means it adds nothing."""
    attrs = " ".join(f'{k}="{" ".join(f"{x:.5g}" for x in v) if isinstance(v, (list, tuple)) else v}"' for k, v in kw.items())
    c = "" if collide else ' contype="0" conaffinity="0"'
    return f'<geom type="{kind}" rgba={rgba} mass="{mass:.4g}"{c} {attrs}/>'


def nema(pos, axis):
    """NEMA17 with its shaft along axis 'x', 'y' or 'z' (body centred at pos), plus its 20T pulley's shaft stub."""
    sx, sy, sz = NEMA17[0]
    size = {"y": (sx, sy, sz), "x": (sy, sx, sz), "z": (sx, sz, sy)}[axis]
    return g("box", NEMA, NEMA17[1], size=size, pos=pos)


def pulley(center, axis, r, w=0.004, mass=0.02):
    a = np.array({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]) * w
    c = np.array(center)
    return g("cylinder", ALU, mass, fromto=[*(c - a), *(c + a)], size=[r])


def belt(c1, r1, c2, r2, axis):
    """Two straight strands of a GT2 belt between pulleys c1, c2 turning about axis (visual only)."""
    c1, c2 = np.array(c1, float), np.array(c2, float)
    a = np.array({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis], float)
    u = (c2 - c1) / np.linalg.norm(c2 - c1)
    n = np.cross(a, u)
    return "".join(g("capsule", BELT, 0, False, fromto=[*(c1 + s * r1 * n), *(c2 + s * r2 * n)], size=[0.0012])
                   for s in (1, -1))


def tubes(z0, z1):
    """One rectangular aluminium tube on the link's axis from z0 to z1 (local), the user's choice: flat faces for
    brackets, cheap. Its 20 mm side lies in the plane the shoulder and elbow bend in (x), where the load is."""
    return g("box", CARBON, TUBE_KG_M * abs(z1 - z0), size=[*TUBE, abs(z1 - z0) / 2], pos=[0, 0, (z0 + z1) / 2])


def encoder(pos, axis):
    size = {"x": (0.0008, 0.0115, 0.0115), "y": (0.0115, 0.0008, 0.0115), "z": (0.0115, 0.0115, 0.0008)}[axis]
    return g("box", PCB, 0.003, False, size=size, pos=pos)


FINGERS = "flat"  # "flat": two parallel pads; "nail": jaw_a has a fingernail toe, jaw_b a rounded rubber tip


def jaws(name):
    """The two gripper jaws (slides along y; 0 = closed). Finger bottoms sit at z -0.070, the tip site's plane."""
    slide = '<joint name="{n}/{j}" type="slide" axis="0 {s} 0" range="0 0.04" damping="5"/>'
    a = slide.format(n=name, j="jaw_a", s=1)
    b = slide.format(n=name, j="jaw_b", s=-1)
    if FINGERS == "flat":
        return f'''<body name="{name}/jaw_a" pos="0 0 -0.024">{a}
                {g("box", PRINT, 0.012, size=[0.012, 0.004, 0.035], pos=[0, 0.004, -0.035])}
                {g("box", PAD, 0.002, size=[0.011, 0.0015, 0.012], pos=[0, 0.0005, -0.058])}
              </body>
              <body name="{name}/jaw_b" pos="0 0 -0.024">{b}
                {g("box", PRINT, 0.012, size=[0.012, 0.004, 0.035], pos=[0, -0.004, -0.035])}
                {g("box", PAD, 0.002, size=[0.011, 0.0015, 0.012], pos=[0, -0.0005, -0.058])}
              </body>'''
    if FINGERS == "round":  # flat jaws with fully rounded tips (r 4 mm = half the finger), as a printed finger would be
        return f'''<body name="{name}/jaw_a" pos="0 0 -0.024">{a}
                {g("box", PRINT, 0.011, size=[0.012, 0.004, 0.033], pos=[0, 0.004, -0.033])}
                {g("capsule", PRINT, 0.001, size=[0.004], fromto=[-0.012, 0.004, -0.066, 0.012, 0.004, -0.066])}
                {g("box", PAD, 0.002, size=[0.011, 0.0015, 0.010], pos=[0, 0.0005, -0.054])}
              </body>
              <body name="{name}/jaw_b" pos="0 0 -0.024">{b}
                {g("box", PRINT, 0.011, size=[0.012, 0.004, 0.033], pos=[0, -0.004, -0.033])}
                {g("capsule", PRINT, 0.001, size=[0.004], fromto=[-0.012, -0.004, -0.066, 0.012, -0.004, -0.066])}
                {g("box", PAD, 0.002, size=[0.011, 0.0015, 0.010], pos=[0, -0.0005, -0.054])}
              </body>'''
    # Fingernail: a 2 cm wedge toe rides on the table and slides under the cloth; its leading edge is a
    # 2 mm-radius rod (rounded, like a filleted print), its top a 29 deg ramp. jaw_b ends in a fully rounded
    # rubber tip (r 4 mm = half the finger) that presses the cloth onto the ramp as the jaws close.
    toe_y, toe_z, heel_y, heel_z = -0.018, -0.068, 0.004, -0.056
    ramp = np.hypot(heel_y - toe_y, heel_z - toe_z) / 2
    tilt = np.degrees(np.arctan2(heel_z - toe_z, heel_y - toe_y))
    return f'''<body name="{name}/jaw_a" pos="0 0 -0.024">{a}
                {g("box", PRINT, 0.012, size=[0.012, 0.004, 0.035], pos=[0, 0.004, -0.035])}
                {g("capsule", PRINT, 0.002, size=[0.002], fromto=[-0.011, toe_y, toe_z, 0.011, toe_y, toe_z])}
                {g("box", PRINT, 0.003, size=[0.011, ramp, 0.0018], pos=[0, (toe_y + heel_y) / 2, (toe_z + heel_z) / 2], euler=[tilt, 0, 0])}
                {g("box", PRINT, 0.002, size=[0.011, (heel_y - toe_y) / 2, 0.0015], pos=[0, (toe_y + heel_y) / 2, -0.0685])}
              </body>
              <body name="{name}/jaw_b" pos="0 0 -0.024">{b}
                {g("box", PRINT, 0.010, size=[0.012, 0.004, 0.027], pos=[0, -0.004, -0.027])}
                {g("capsule", PAD, 0.002, size=[0.004], fromto=[-0.011, -0.004, -0.054, 0.011, -0.004, -0.054])}
              </body>'''


def arm(name, mirror=False):
    """One arm in its shoulder frame (origin on the j1 axis). mirror: the right arm, a mirror image across y = 0."""
    s = -1 if mirror else 1
    Y = lambda y: s * y  # noqa: E731
    ax = lambda a: {"x": f"{s} 0 0", "y": "0 -1 0", "z": f"0 0 {s}"}[a]  # mirror flips x and z axes (pseudo-vectors)
    j = lambda n, a, rng: f'<joint name="{name}/{n}" axis="{ax(a)}" range="{rng}" damping="0.5" armature="0.01"/>'  # noqa: E731
    jz2 = -0.06   # j2 axis below j1
    jz3 = -0.125  # j3 horn face
    return f'''
  <body name="{name}/j1" pos="0 0 0">{j("shoulder_flex", "y", "-40 150")}
    {g("cylinder", ALU, 0.02, fromto=[0, Y(-0.03), 0, 0, Y(0.07), 0], size=[0.004])}
    {pulley([0, Y(0.065), 0], "y", R100, mass=0.04)}
    {g("box", PRINT, 0.07, size=[0.03, 0.028, 0.02], pos=[0, 0, -0.03])}
    {g("box", PRINT, 0.03, size=[0.012, 0.045, 0.02], pos=[-0.04, Y(-0.03), jz2])}
    {nema([-0.073, Y(-0.07), jz2], "x")}
    {pulley([-0.050, Y(-0.07), jz2], "x", R20, mass=0.01)}
    {g("cylinder", ALU, 0.01, fromto=[-0.054, Y(-0.045), jz2 - 0.035, -0.036, Y(-0.045), jz2 - 0.035], size=[0.0025])}
    {pulley([-0.050, Y(-0.045), jz2 - 0.035], "x", R60, w=0.003, mass=0.015)}
    {pulley([-0.040, Y(-0.045), jz2 - 0.035], "x", R20, w=0.003, mass=0.005)}
    {belt([-0.050, Y(-0.07), jz2], R20, [-0.050, Y(-0.045), jz2 - 0.035], R60, "x")}
    {belt([-0.040, Y(-0.045), jz2 - 0.035], R20, [-0.040, 0, jz2], R100, "x")}
    {encoder([-0.0, Y(-0.034), 0], "y")}
    <body name="{name}/j2" pos="0 0 {jz2}">{j("shoulder_abduct", "x", "-10 90")}
      {g("cylinder", ALU, 0.01, fromto=[-0.05, 0, 0, 0.03, 0, 0], size=[0.004])}
      {pulley([-0.040, 0, 0], "x", R100, mass=0.04)}
      {encoder([0.033, 0, 0], "x")}
      {g("box", PRINT, 0.04, size=[0.025, 0.03, 0.022], pos=[0, 0, -0.02])}
      {g("box", SERVO, STS[1], size=STS[0], pos=[0, Y(0.011), jz3 + 0.0175 - jz2])}
      <body name="{name}/upper_arm" pos="0 0 {jz3 - jz2}">{j("upper_arm_twist", "z", "-70 70")}
        {g("cylinder", PRINT, 0.01, fromto=[0, 0, 0, 0, 0, -0.008], size=[0.012])}
        {g("box", PRINT, 0.06, size=[0.03, 0.03, 0.022], pos=[0, 0, -0.03])}
        {g("box", SERVO, STS[1], size=[STS[0][0], STS[0][2], STS[0][1]], pos=[-0.042, Y(0.008), -0.04])}
        {pulley([-0.042, Y(0.03), -0.04], "y", R20, mass=0.005)}
        {belt([-0.042, Y(0.03), -0.04], R20, [0, Y(0.03), -(L1 + jz3)], R40, "y")}
        {tubes(-0.05, -(L1 + jz3) + 0.014)}
        <body name="{name}/forearm" pos="0 0 {-(L1 + jz3)}">{j("elbow", "y", "0 145")}
          {g("cylinder", PRINT, 0.03, fromto=[0, Y(-0.025), 0, 0, Y(0.028), 0], size=[0.014])}
          {pulley([0, Y(0.03), 0], "y", R40, mass=0.015)}
          {encoder([0, Y(-0.028), 0], "y")}
          {tubes(-0.012, -(L2 - 0.03))}
          {g("box", PRINT, 0.02, size=[0.026, 0.02, 0.01], pos=[0, 0, -(L2 - 0.035)])}
          {g("box", SERVO, STS[1], size=[STS[0][0], STS[0][2], STS[0][1]], pos=[0, 0, -L2 + 0.012])}
          <body name="{name}/wrist" pos="0 0 {-L2}">{j("wrist_flex", "y", "-110 80")}
            {g("box", PRINT, 0.015, size=[0.02, 0.026, 0.004], pos=[0, 0, -0.022])}
            {g("box", SERVO, STS[1], size=STS[0], pos=[0, Y(0.011), -0.0435])}
            <body name="{name}/hand" pos="0 0 -0.061">{j("wrist_roll", "z", "-90 90")}
              {g("box", PRINT, 0.04, size=[0.022, 0.045, 0.012], pos=[0, 0, -0.012])}
              {g("box", SERVO, STS[1], size=[STS[0][1], STS[0][0], STS[0][2]], pos=[0.0, 0, 0.012 - 0.0])}
              {jaws(name)}
              <site name="{name}/tip" pos="0 0 -0.094" xyaxes="0 0 -1 0 1 0" size="0.004" group="4"/>  <!-- x axis = finger direction -->
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>'''


def stand_parts(s):
    """Shoulder housing and the j1 stepper, fixed to the shoulder bar (world frame offsets from the shoulder)."""
    Y = lambda y: s * y  # noqa: E731
    return "".join([
        g("box", PRINT, 0, size=[0.018, 0.004, 0.03], pos=[0, Y(-0.034), 0.022]),    # inner cheek, j1 bearing
        g("box", PRINT, 0, size=[0.018, 0.004, 0.03], pos=[0, Y(0.054), 0.022]),     # outer cheek, short: clears the twist servo
        nema([-0.075, Y(0.035), 0.11], "y"),
        pulley([-0.075, Y(0.075), 0.11], "y", R20, mass=0),
        g("cylinder", ALU, 0, fromto=[-0.035, Y(0.058), 0.06, -0.035, Y(0.08), 0.06], size=[0.0025]),
        pulley([-0.035, Y(0.075), 0.06], "y", R60, w=0.003, mass=0),
        pulley([-0.035, Y(0.065), 0.06], "y", R20, w=0.003, mass=0),
        belt([-0.075, Y(0.075), 0.11], R20, [-0.035, Y(0.075), 0.06], R60, "y"),
        belt([-0.035, Y(0.065), 0.06], R20, [0, Y(0.065), 0], R100, "y"),
        g("box", PRINT, 0, size=[0.035, 0.03, 0.005], pos=[-0.045, Y(0.03), 0.06]),  # motor plate on the bar
    ])


COVER = [0.95, 0.95, 0.93, 1]


def _rgba(c):
    return [float(x) for x in c.strip('"').split()]


def shell(spec):
    """Covered look, after the reference robot (JobToRob video): white housings over the shoulders, elbow and wrist,
    the carbon tubes and the hand left bare. The motors, belts and pulleys stay in the model for their mass but go to
    geom group 3, which cameras don't render. Covers are visual only: no mass, no collisions."""
    hide_all, keep = (_rgba(c) for c in (SERVO, CARBON))
    for b in spec.bodies:
        side = b.name[0] if b.name[:2] in ("L/", "R/") or b.name in ("Lstand", "Rstand") else None
        if side is None:
            continue
        part = b.name.split("/")[-1]
        for gm in b.geoms:
            rgba = list(gm.rgba)
            if part in ("hand", "jaw_a", "jaw_b"):
                if np.allclose(rgba, hide_all):
                    gm.group = 3
            elif not np.allclose(rgba, keep):
                gm.group = 3
        s = 1 if side == "L" else -1
        covers = {
            "stand": [("ellipsoid", [0.06, 0.05, 0.06], [-0.05, s * 0.035, 0.075])],
            "j1": [("ellipsoid", [0.06, 0.07, 0.05], [-0.035, -s * 0.03, -0.045])],
            "j2": [("box", [0.028, 0.032, 0.04], [0, 0, -0.035])],
            "upper_arm": [("box", [0.04, 0.035, 0.03], [-0.015, 0, -0.035])],
            "forearm": [("cylinder", [0.017, 0.03, 0], [0, 0, 0]), ("box", [0.028, 0.024, 0.022], [0, 0, -(L2 - 0.025)])],
            "wrist": [("box", [0.022, 0.03, 0.03], [0, s * 0.005, -0.035])],
        }.get(part.replace("Lstand", "stand").replace("Rstand", "stand"), [])
        for kind, size, pos in covers:
            gm = b.add_geom(type=getattr(mujoco.mjtGeom, f"mjGEOM_{kind.upper()}"), size=size, pos=pos, rgba=COVER,
                            contype=0, conaffinity=0, mass=0)
            if kind == "cylinder":  # the elbow cover lies along the elbow axis (y)
                gm.quat = [0.7071068, 0.7071068, 0, 0]


def actuators(name):
    """Position motors with each drive's torque: stepper holding x belt ratio, servo stall. Gains are illustrative."""
    rows = [("shoulder_flex", NEMA_NM * 15), ("shoulder_abduct", NEMA_NM * 15), ("upper_arm_twist", SERVO_NM),
            ("elbow", SERVO_NM * 2), ("wrist_flex", SERVO_NM), ("wrist_roll", SERVO_NM)]
    out = "".join(f'<position name="{name}/{j}" joint="{name}/{j}" kp="30" kv="1" forcerange="{-f} {f}" '
                  f'inheritrange="1"/>' for j, f in rows)
    # gripper: stiff position control capped at 20 N squeeze (STS3215 through a ~1 cm pinion could give far more);
    # 200 N/m only squeezed 0.4 N on 2 mm of cloth and the cloth slipped out (2026-12-25)
    return out + f'<position name="{name}/gripper" joint="{name}/jaw_a" kp="10000" kv="20" forcerange="-20 20" inheritrange="1"/>'


WORK = " ".join(f"{np.radians(a):.4f}" for a in (30, 10, 0, 50, -80, 0))  # keyframes are radians: arm forward, hand down


def robot_xml():
    """The robot for any scene: (worldbody part: stand, head and both arms; sections after the worldbody)."""
    col_x = SX - 0.09
    world = f'''
  <!-- stand: 2040 aluminium column and shoulder bar, head with a stereo camera -->
  <geom name="column" type="box" size=".02 .01 {(H + 0.95) / 2:.4f}" pos="{col_x} 0 {(H + 0.95) / 2 - 0.75:.4f}" rgba={ALU}/>
  <geom name="bar" type="box" size=".01 {SY + 0.09} .02" pos="{SX - 0.06} 0 {H + 0.075}" rgba={ALU}/>
  <geom name="head" type="box" size=".02 .06 .016" pos="{EYE[0] - 0.025} 0 {EYE[2]}" rgba=".1 .1 .12 1"/>
  <geom name="head_boom" type="box" size="{(EYE[0] - 0.025 - col_x) / 2:.4f} .01 .01" pos="{(EYE[0] - 0.025 + col_x) / 2:.4f} 0 {EYE[2]}" rgba={ALU}/>
  <geom type="cylinder" fromto="{col_x + 0.03} .03 {H + 0.24} {col_x + 0.035} .03 {H + 0.24}" size=".007" rgba=".3 .3 .6 1"/>
  <geom type="cylinder" fromto="{col_x + 0.03} -.03 {H + 0.24} {col_x + 0.035} -.03 {H + 0.24}" size=".007" rgba=".3 .3 .6 1"/>
  <body name="L" pos="{SX} {SY} {H}">{arm("L")}</body>
  <body name="R" pos="{SX} {-SY} {H}">{arm("R", mirror=True)}</body>
  <body name="Lstand" pos="{SX} {SY} {H}">{stand_parts(1)}</body>
  <body name="Rstand" pos="{SX} {-SY} {H}">{stand_parts(-1)}</body>'''
    tail = f'''
<contact>
  <exclude body1="L/jaw_a" body2="L/jaw_b"/><exclude body1="R/jaw_a" body2="R/jaw_b"/>
  <exclude body1="L/j1" body2="Lstand"/><exclude body1="R/j1" body2="Rstand"/>
</contact>
<equality><joint joint1="L/jaw_a" joint2="L/jaw_b"/><joint joint1="R/jaw_a" joint2="R/jaw_b"/></equality>
<actuator>{actuators("L")}{actuators("R")}</actuator>'''
    return world, tail


def model_xml():
    world, tail = robot_xml()
    return f'''<mujoco model="human_like_arms">
<compiler angle="degree" autolimits="true"/>
<option timestep="0.002"/>
<visual><global offwidth="1600" offheight="1200"/><headlight diffuse=".55 .55 .55" ambient=".35 .35 .35"/></visual>
<worldbody>
  <light pos="0.3 -0.5 1.6" dir="-0.2 0.3 -1" diffuse=".6 .6 .6"/>
  <geom type="plane" size="2 2 .1" pos="0 0 -0.75" rgba=".42 .4 .38 1"/>
  <geom name="table" type="box" size=".5 .5 .02" pos="{SX + 0.52} 0 -0.02" rgba=".72 .58 .4 1"/>
  <geom name="garment" type="box" size=".3 .3 .001" pos="{SX + 0.35} 0 .001" rgba=".2 .4 .8 1" contype="0" conaffinity="0"/>{world}
</worldbody>{tail}
<keyframe><key name="work" qpos="{WORK} 0.02 0.02 {WORK} 0.02 0.02" ctrl="{WORK} 0.02 {WORK} 0.02"/></keyframe>
</mujoco>'''


JOINTS = ["shoulder_flex", "shoulder_abduct", "upper_arm_twist", "elbow", "wrist_flex", "wrist_roll"]


def report(m):
    d = mujoco.MjData(m)
    arm_bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("L/")]
    print(f"left arm moving mass: {sum(m.body_mass[b] for b in arm_bodies):.2f} kg "
          f"(+ {sum(m.body_mass[b] for b in range(m.nbody) if m.body(b).name == 'Lstand'):.2f} kg on the bar)")
    # holding torque over random poses (gravity), against what each drive gives continuously:
    # steppers ~50% of holding torque x ratio (torque falls with speed), servos ~1/3 of stall
    qadr = [m.joint(f"L/{j}").qposadr[0] for j in JOINTS]
    dadr = [m.joint(f"L/{j}").dofadr[0] for j in JOINTS]
    lo, hi = m.jnt_range[[m.joint(f"L/{j}").id for j in JOINTS]].T
    rng = np.random.default_rng(0)
    worst = np.zeros(6)
    for q in rng.uniform(lo, hi, size=(20000, 6)):
        d.qpos[qadr] = q  # compiled ranges are already radians
        mujoco.mj_forward(m, d)
        worst = np.maximum(worst, np.abs(d.qfrc_bias[dadr]))
    ok = [NEMA_NM * 15 * .5, NEMA_NM * 15 * .5, SERVO_NM / 3, SERVO_NM / 3 * 2, SERVO_NM / 3, SERVO_NM / 3]
    print(f"{'joint':>16} {'worst holding torque':>21} {'drive gives (all day)':>22}")
    for jn, t, o in zip(JOINTS, worst, ok):
        print(f"{jn:>16} {t:17.2f} N.m {o:18.2f} N.m  {'OK' if t <= o else 'TOO WEAK x%.1f' % (t / o)}")
    # self-collisions: random poses within the ranges, which body pairs touch (both arms move, mirrored)
    hits, n = {}, 5000
    qall = [m.joint(f"{a}/{j}").qposadr[0] for a in "LR" for j in JOINTS]
    for q in rng.uniform(lo, hi, size=(n, 6)):
        d.qpos[:] = 0
        d.qpos[qall] = np.concatenate([q, q])
        mujoco.mj_forward(m, d)
        pairs = set()
        for c in d.contact[:d.ncon]:
            if {m.geom(c.geom1).name, m.geom(c.geom2).name} & {"table", "garment"}:
                continue  # poses below the table top are the task's limit, not a design problem
            b1, b2 = (m.body(m.geom_bodyid[c.geom[k]]).name or m.geom(c.geom[k]).name for k in (0, 1))
            if c.dist < -0.001 and "L/" in b1 + b2:  # contacts involving the left arm
                pairs.add(tuple(sorted((b1, b2))))
        for p in pairs:
            hits[p] = hits.get(p, 0) + 1
    print(f"self-collisions over {n} random poses (left arm):")
    for p, k in sorted(hits.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {p[0]:>14} <-> {p[1]:<14} {k / n * 100:5.1f}% of poses")
    if not hits:
        print("  none")


def render(m, out):
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("work").id)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    views = [  # (title, lookat, distance, azimuth, elevation)
        ("Whole robot, working pose", [SX + 0.12, 0, 0.3], 1.55, 140, -20),
        ("Shoulder: j1 belt (bar) and j2 belt (yoke)", [SX - 0.02, SY, H - 0.03], 0.32, 120, -15),
        ("Upper arm: twist servo, elbow servo and 2:1 belt", d.xpos[m.body("L/upper_arm").id] + [0, 0, -0.1], 0.42, 70, -10),
        ("Wrist and parallel gripper", d.xpos[m.body("L/hand").id] + [0, 0, -0.02], 0.25, 150, -5),
    ]
    font = ImageFont.truetype("arial.ttf", 18)
    tiles = []
    for title, look, dist, az, el in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        ImageDraw.Draw(im).text((10, 8), title, font=font, fill=(255, 255, 255))
        tiles.append(np.asarray(im))
    r.close()
    sheet = Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    full = Image.new("RGB", (sheet.width, sheet.height + 40), (30, 30, 30))
    full.paste(sheet, (0, 0))
    dr = ImageDraw.Draw(full)
    legend = [("printed part", (237, 237, 230)), ("NEMA17 stepper", (115, 120, 128)), ("STS3215 servo", (20, 26, 36)),
              ("pulley", (199, 204, 212)), ("belt", (13, 13, 13)), ("carbon tube", (38, 38, 41)), ("encoder", (26, 128, 51))]
    for k, (t, c) in enumerate(legend):
        dr.rectangle([10 + k * 180, sheet.height + 10, 30 + k * 180, sheet.height + 30], fill=c, outline=(200, 200, 200))
        dr.text((36 + k * 180, sheet.height + 10), t, font=font, fill=(230, 230, 230))
    full.save(out)
    print("saved", out)


if __name__ == "__main__":
    xml = model_xml()
    (HERE / "models").mkdir(exist_ok=True)
    (HERE / "models/arm_design.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    report(m)
    (HERE / "out").mkdir(exist_ok=True)
    render(m, HERE / "out/arm_design.png")
