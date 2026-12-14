"""Reach check: where can one SO-101 put its fingertip at table height, pointing down?

Samples random joint configurations with forward kinematics and keeps the fingertip
positions near the table. Prints reach statistics in the arm's base frame.
"""
from pathlib import Path

import mujoco
import numpy as np

SO101 = Path(__file__).parent / "third_party/menagerie/robotstudio_so101/so101.xml"
N = 200_000
TABLE_Z = (0.0, 0.03)  # fingertip height band above the table, metres
DOWN_TOL = 0.5  # cos(60 deg): fingers must point at least this much downward


def sample_workspace(seed=0):
    m = mujoco.MjModel.from_xml_path(str(SO101))
    d = mujoco.MjData(m)
    site = m.site("gripperframe").id
    rng = np.random.default_rng(seed)
    lo, hi = m.jnt_range[:5, 0], m.jnt_range[:5, 1]
    pts = []
    for q in rng.uniform(lo, hi, size=(N, 5)):
        d.qpos[:5] = q
        mujoco.mj_kinematics(m, d)
        p = d.site_xpos[site]
        # the site's x axis points out of the fingers (quat="1 0 1 0" on the site)
        approach = d.site_xmat[site].reshape(3, 3)[:, 0]
        if TABLE_Z[0] <= p[2] <= TABLE_Z[1] and approach[2] < -DOWN_TOL:
            pts.append([*p, -approach[2]])
    return np.array(pts)  # columns: x, y, z, downwardness (1 = straight down)


if __name__ == "__main__":
    pts = sample_workspace()
    assert len(pts) > 100, "too few table-height samples; check the site and axis assumptions"
    for label, tol in [("within 60 deg of down", DOWN_TOL), ("within 25 deg of down", 0.9)]:
        p = pts[pts[:, 3] >= tol]
        r = np.hypot(p[:, 0], p[:, 1])
        print(f"{label}: {len(p)} samples, horizontal reach p50 {np.median(r):.3f}  p95 {np.percentile(r, 95):.3f}  max {r.max():.3f} m")
    np.save(Path(__file__).parent / "workspace.npy", pts)
