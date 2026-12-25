"""Pictures for the layout test: each design in the ironing-board scene, both arms reaching the towel's far edge and
both lifting high near the edge. Usage: layout_render.py  ->  out/layout_designs.png"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import layout_test as L
import towel as T

DESIGNS = [  # (label, base height above the board, link scale)
    ("today: base 2 cm, stock links", 0.02, 1.0),
    ("riser 15 cm, stock links", 0.15, 1.0),
    ("riser 25 cm, links x1.3", 0.25, 1.3),
]
TARGETS = {"reach far edge": (0.12, 0.07, None), "lift near edge": (-0.12, 0.07, "max")}


def stretch(s):
    def mod(arm):
        for name in ("lower_arm", "wrist"):
            b = arm.body(name)
            p0 = np.array(b.pos)
            if s != 1:  # grey tube over the gap the longer link opens between the stock meshes
                b.parent.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.013, 0, 0], fromto=[*p0, *(p0 * s)],
                                  contype=0, conaffinity=0, rgba=[.55, .55, .6, 1])
        L.scale_links(arm, s)
    return mod


def pick(h, s, y_base, target, rng):
    """Joint angles with the fingertip pointing down at target (x, y, z); z 'max' = highest such pose over (x, y)."""
    m = L.arm_model(s)
    d = mujoco.MjData(m)
    site = m.site("gripperframe").id
    lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
    base = np.array([T.ARM_X, y_base, h])
    best, best_q = np.inf, None
    for q in rng.uniform(lo, hi, size=(60_000, 5)):
        d.qpos[:5] = q
        mujoco.mj_kinematics(m, d)
        p = base + d.site_xpos[site]
        if -d.site_xmat[site][6] < L.TILT or p[2] < 0:  # [6]: z component of the site x axis (finger direction)
            continue
        xy = np.hypot(p[0] - target[0], p[1] - target[1])
        cost = xy + abs(p[2] - 0.01) if target[2] is None else (np.inf if xy > 0.02 else -p[2])
        if cost < best:
            best, best_q = cost, q.copy()
    return best_q


def render(h, s, pose, rng):
    T.ARM_Z, T.ARM_MOD = h, stretch(s)
    T.HEADS["ego"] = ([T.ARM_X + 0.12, 0.0, 0.30 + h], [T.TOWEL_X, 0.0, 0.0])  # eyes rise with the shoulders
    m, d = T.build(15)
    x, y, z = TARGETS[pose]
    for prefix, sign in (("left/", 1), ("right/", -1)):
        qadr = T.arm_idx(m, prefix)[0]
        d.qpos[qadr] = pick(h, s, sign * T.ARM_Y, (x, sign * y, z), rng)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.06, 0, 0.2]
    cam.distance, cam.azimuth, cam.elevation = 1.35, 135, -18
    r.update_scene(d, camera=cam)
    img = r.render()
    r.close()
    return img


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    rows = []
    for label, h, s in DESIGNS:
        tiles = []
        for pose in TARGETS:
            im = Image.fromarray(render(h, s, pose, rng))
            ImageDraw.Draw(im).text((8, 8), f"{label} - {pose}", fill=(255, 255, 255))
            tiles.append(np.asarray(im))
        rows.append(np.hstack(tiles))
    T.OUT.mkdir(exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(T.OUT / "layout_designs.png")
    print("saved", T.OUT / "layout_designs.png")
