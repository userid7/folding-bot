"""Option 2: flat replacement fingertips for the SO-101 gripper. Two 2 mm pads whose faces meet flat along their
whole length at the closed joint limit; the fixed pad ends in a thin (0.8 mm) lip for sliding under cloth.
add_fingertips(spec) adds them (gripper frame = fixed jaw body). Usage: fingertips.py <spike dir> -> prints gaps."""
import sys
import numpy as np, mujoco

Q_CLOSED = -0.17                   # gripper joint at which the pad faces touch (the servo's closed command)
FACE_X = -0.0065                   # shared face plane, gripper frame (stock fixed-tip face is at -7.3 mm)
Z_TOP, Z_END = -0.080, -0.112      # pads cover the last 2.4 cm of the stock jaws and reach 7 mm past them
LIP = 0.005                        # thin lip length at the fixed pad's end
TH, LIP_TH, W = 0.002, 0.0008, 0.016
ORANGE = [1, 0.45, 0.1, 1]
PAD_FRICTION = 1.0  # MuJoCo default; bare PLA on cotton is ~0.3-0.5, rubber ~1 (rough guesses, not measured)


def _moving_frame(spec):
    """Pose of the moving-jaw body in the gripper frame at Q_CLOSED (from a bare compile)."""
    m = spec.compile(); d = mujoco.MjData(m)
    d.qpos[m.joint("gripper").qposadr[0]] = Q_CLOSED
    mujoco.mj_kinematics(m, d)
    g, mv = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
    Rg = d.xmat[g].reshape(3, 3)
    return Rg.T @ d.xmat[mv].reshape(3, 3), Rg.T @ (d.xpos[mv] - d.xpos[g])


def add_fingertips(spec, prefix=""):
    Rm, om = _moving_frame(spec)
    zc, zl = (Z_TOP + Z_END + LIP) / 2, (Z_TOP - Z_END - LIP) / 2
    fixed = spec.body(prefix + "gripper")
    fixed.add_geom(name=prefix + "tip_fixed", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TH / 2, W / 2, zl],
                   pos=[FACE_X - TH / 2, 0, zc], rgba=ORANGE, friction=[PAD_FRICTION, 0.005, 0.0001])
    fixed.add_geom(name=prefix + "tip_fixed_lip", type=mujoco.mjtGeom.mjGEOM_BOX, size=[LIP_TH / 2, W / 2, LIP / 2],
                   pos=[FACE_X - LIP_TH / 2, 0, Z_END + LIP / 2], rgba=ORANGE, friction=[PAD_FRICTION, 0.005, 0.0001])
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rm.T.flatten())  # gripper-frame axes expressed in the moving frame
    moving = spec.body(prefix + "moving_jaw_so101_v1")
    centre = np.array([FACE_X + TH / 2, 0, (Z_TOP + Z_END) / 2])
    moving.add_geom(name=prefix + "tip_moving", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[TH / 2, W / 2, (Z_TOP - Z_END) / 2], pos=Rm.T @ (centre - om), quat=q, rgba=ORANGE, friction=[PAD_FRICTION, 0.005, 0.0001])
    # IK aims the pad tips, and points the hinge->closed-tip line straight down (its x axis is IK's "approach"):
    # then the closed pinch is the lowest point of the moving tip's arc, so the tip sweeps along the board into it
    # instead of hitting the board mid-swing (it dips 3.9 mm below the fixed tip when the fingers point down).
    hinge = om  # the gripper joint axis (moving body z) runs along the gripper's y through the moving body origin
    u = np.array([FACE_X, 0, Z_END]) - hinge; u[1] = 0; u /= np.linalg.norm(u)
    th = np.arctan2(-u[2], u[0])  # rotation about y that takes x to u
    site = spec.site(prefix + "gripperframe")
    site.pos = [FACE_X, 0, Z_END + 0.002]
    site.quat = [np.cos(th / 2), 0, np.sin(th / 2), 0]


if __name__ == "__main__":
    spike = sys.argv[1]
    spec = mujoco.MjSpec.from_file(f"{spike}/third_party/menagerie/robotstudio_so101/so101.xml")
    add_fingertips(spec)
    m = spec.compile(); d = mujoco.MjData(m)
    a, b = m.geom("tip_moving").id, m.geom("tip_fixed").id
    for q in (Q_CLOSED, 0.0, 0.5, 1.0):
        d.qpos[m.joint("gripper").qposadr[0]] = q
        mujoco.mj_forward(m, d)
        Rg = d.xmat[m.body("gripper").id].reshape(3, 3)
        R = Rg.T @ d.geom_xmat[a].reshape(3, 3); p = Rg.T @ (d.geom_xpos[a] - d.xpos[m.body("gripper").id])
        hz = m.geom_size[a][2]
        ends = [p + R @ [-m.geom_size[a][0], 0, s * hz] for s in (1, -1)]  # face top/bottom
        print(f"q={q:+.2f}: moving-face x at top {ends[0][0] * 1000:+.1f} mm, at tip {ends[1][0] * 1000:+.1f} mm "
              f"(fixed face {FACE_X * 1000:+.1f}) -> tip opening {(ends[1][0] - FACE_X) * 1000:.1f} mm")
