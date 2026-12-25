"""fold_score on synthetic towels: flat = not folded, a perfect mirror fold = 0, a slid towel = drift."""
import numpy as np

import arm_scene as S


def grid(n=21, side=0.40, yaw=0.0):
    s = np.linspace(-side / 2, side / 2, n)
    x, y = np.meshgrid(s, s, indexing="ij")
    v = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], axis=1)
    c, sn = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return v @ np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]])


def test_fold_score():
    for yaw in (0.0, 7.0):
        v0 = grid(yaw=yaw)
        flat = S.fold_score(v0, v0, yaw)
        assert 21 < flat["fold_err_cm"] < 23 and not flat["folded"] and flat["drift_cm"] == 0, flat
        u = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
        lu = v0 @ u
        folded = v0 - np.outer(2 * np.minimum(lu, 0), u) + np.outer(lu < 0, [0, 0, 0.008])  # near half onto the far
        perfect = S.fold_score(v0, folded, yaw)
        assert perfect["fold_err_cm"] < 0.1 and perfect["drift_cm"] < 0.1 and perfect["success"], perfect
        slid = S.fold_score(v0, folded + [0.05, 0, 0], yaw)
        assert slid["fold_err_cm"] < 0.1 and slid["drift_cm"] > 4.9 and not slid["success"], slid


if __name__ == "__main__":
    test_fold_score()
    print("ok")
