"""Record scripted folds as a LeRobot v3 dataset, in the real robot's format (bi_so_follower).

Every episode is kept, failures included; labels go to sim_labels.jsonl beside the data. Filter at training time,
e.g. successes only for ACT; weight by progress for the practice loop later (decision 0007).

  observation.state, action   12 floats: left_*.pos then right_*.pos. Arm joints in degrees, gripper 0-100
                              (LeRobot's SO-101 units with use_degrees=True). action = the commanded joint targets.
  observation.images.left_eye / right_eye   head stereo pair, 240x320 RGB, 30 fps
  ee_pose                     20 floats, not a policy input (no "observation." prefix, so LeRobot skips it): per
                              arm, the gripper tip (gripperframe site) in the left-eye camera frame (x right, y up,
                              -z forward; metres), its rotation as 6D (first two columns), gripper 0-100. The same
                              frame a head-mounted human video gives hands in, so human and robot data can share
                              an action format later (an end-effector action = the next frame's ee_pose).

Degrees are measured from the MuJoCo model's zero pose. The real arm's zero comes from LeRobot calibration and
will differ by a per-joint offset: measure it on the first real calibration (a known pose read in sim and real).

Usage: python spike/record.py N [A B C ...] [--name towel_v0] [--seed 0]
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import fold as F
import towel as T

FPS = 30
H, W = 240, 320  # shortcut: low resolution for render speed; raise if grasps fail for lack of detail
TASK = "Fold the towel in half."  # one instruction for every strategy: the policy picks push or pull itself
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
NAMES = [f"{side}_{j}.pos" for side in ("left", "right") for j in JOINTS]
CAMS = {"left_eye": "eye_left", "right_eye": "eye_right"}  # dataset key -> MuJoCo camera
EE_NAMES = [f"{side}_ee.{k}" for side in ("left", "right")
            for k in ("x", "y", "z", "r11", "r21", "r31", "r12", "r22", "r32", "gripper")]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (12,), "names": NAMES},
    "action": {"dtype": "float32", "shape": (12,), "names": NAMES},
    "ee_pose": {"dtype": "float32", "shape": (20,), "names": EE_NAMES},
    **{f"observation.images.{k}": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
       for k in CAMS},
}


def joints(m, d, source):
    """12 values in LeRobot units, from joint positions (source='qpos') or commanded targets (source='ctrl')."""
    out = []
    for prefix in ("left/", "right/"):
        qadr, _, act, gact = T.arm_idx(m, prefix)
        g = m.joint(prefix + "gripper")
        lo, hi = m.jnt_range[g.id]
        arm, grip = (d.qpos[qadr], d.qpos[g.qposadr[0]]) if source == "qpos" else (d.ctrl[act], d.ctrl[gact])
        out += [*np.degrees(arm), 100 * (grip - lo) / (hi - lo)]
    return np.array(out, dtype=np.float32)


def ee_pose(m, d):
    """20 values: per arm, gripper-tip position and 6D rotation in the left-eye camera frame, then gripper 0-100."""
    cam = m.camera("eye_left").id
    c, R = d.cam_xpos[cam], d.cam_xmat[cam].reshape(3, 3)  # columns = camera axes in world
    grips = joints(m, d, "qpos")[[5, 11]]
    out = []
    for prefix, grip in zip(("left/", "right/"), grips):
        s = m.site(prefix + "gripperframe").id
        rot = R.T @ d.site_xmat[s].reshape(3, 3)
        out += [*(R.T @ (d.site_xpos[s] - c)), *rot[:, 0], *rot[:, 1], grip]
    return np.array(out, dtype=np.float32)


class Recorder:
    """T.RECORD callback: grabs a frame every 1/FPS s of sim time."""

    def __init__(self):
        self.frames, self.next_t, self.r = [], None, None

    def __call__(self, m, d):
        if self.next_t is None:
            self.next_t = d.time
        if d.time + 1e-9 < self.next_t:
            return
        self.next_t += 1 / FPS
        if self.r is None:
            self.r = mujoco.Renderer(m, H, W)
            # 217 -> 72 ms/image. The cost is the arms' ~700k mesh triangles, not resolution
            # shortcut: simplifying the arm meshes is the next speed-up if demo generation is too slow
            self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        frame = {"observation.state": joints(m, d, "qpos"), "action": joints(m, d, "ctrl"), "ee_pose": ee_pose(m, d),
                 "task": TASK}
        for key, cam in CAMS.items():
            self.r.update_scene(d, camera=cam)
            frame[f"observation.images.{key}"] = self.r.render().copy()
        self.frames.append(frame)

    def close(self):
        if self.r is not None:
            self.r.close()


def progress(res):
    """Episode label, per decision 0007: 1 success, 0.5 folded, 0.25 grasped and lifted, 0 otherwise."""
    if res.get("success"):
        return 1.0
    if res.get("folded"):
        return 0.5
    return 0.25 if res.get("ok") else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("strategies", nargs="*", default=["B"])
    ap.add_argument("--name", default="towel_v0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = T.OUT / "data" / args.name
    ds = LeRobotDataset.create(repo_id=f"local/{args.name}", fps=FPS, features=FEATURES, root=root,
                               robot_type="bi_so_follower", use_videos=True)
    rng = np.random.default_rng(args.seed)
    labels = []
    for i in range(args.n):
        strategy = args.strategies[i % len(args.strategies)]
        dx = float(rng.uniform(-0.01, 0.01))
        rec = Recorder()
        T.RECORD = rec
        t0 = time.perf_counter()
        try:
            res = F.fold_trial(strategy, dx=dx)
        finally:
            T.RECORD = None
            rec.close()
        sim_s = time.perf_counter() - t0
        label = {"strategy": strategy, "dx": dx, "seed": args.seed, "trial": i, "frames": len(rec.frames),
                 "progress": progress(res), **res}
        if rec.frames:  # an unreachable plan never moves the arms: nothing to keep
            for f in rec.frames:
                ds.add_frame(f)
            t1 = time.perf_counter()
            ds.save_episode()
            label["episode_index"] = ds.meta.total_episodes - 1
            label["encode_s"] = time.perf_counter() - t1
        label["sim_render_s"] = sim_s
        labels.append(label)
        print(f"trial {i} {strategy} dx={dx * 100:+.2f} cm: progress {label['progress']}, {len(rec.frames)} frames, "
              f"sim+render {sim_s:.0f} s, encode {label.get('encode_s', 0):.0f} s  {res.get('reason', '')}")
    ds.finalize()
    with open(root / "sim_labels.jsonl", "w") as fh:
        for label in labels:
            fh.write(json.dumps(label, default=float) + "\n")
    kept = [x for x in labels if x["frames"]]
    print(f"{len(kept)} episodes in {root}; success {sum(x['progress'] == 1 for x in labels)}/{args.n}")


if __name__ == "__main__":
    main()
