"""Record scripted folds of the 40 cm towel by the human-like arms (decision 0008) as a LeRobot v3 dataset.

Every episode is kept, failures included; labels go to sim_labels.jsonl beside the data. Filter at training time
(e.g. success only for ACT); the practice loop weights by progress later (decision 0007).

  observation.state  16 floats, per arm (left then right): 6 joint angles (degrees from the model's zero), gripper
                     0-100 (jaw opening), gripper load (N, the jaw motor's force: the STS3215 reports it)
  action             14 floats, per arm: the 6 commanded joint angles (degrees), commanded gripper 0-100
  observation.images.left_eye / right_eye   head stereo pair (arm_scene.EYES, 65 deg lens), 240x320 RGB, 30 fps

No wrist camera, by the user's choice. Each episode places the towel at random: 0-2 cm toward the robot, up to
3 cm sideways, up to 8 deg rotated (the range where every waypoint is reachable).

Usage: python spike/record_arm.py N [--name towel40_v0] [--seed 0]
"""
import argparse
import json
import time

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import arm_scene as S
import towel as T

FPS = 30
H, W = 240, 320  # shortcut: low resolution for render speed; raise if the policy misses the towel's corners
TASK = "Fold the towel in half."
STATE = [n for side in ("left", "right") for n in
         [f"{side}_{j}.pos" for j in S.JOINTS] + [f"{side}_gripper.pos", f"{side}_gripper.load"]]
ACTION = [n for side in ("left", "right") for n in [f"{side}_{j}.pos" for j in S.JOINTS] + [f"{side}_gripper.pos"]]
CAMS = {"left_eye": "eye_left", "right_eye": "eye_right"}
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (len(STATE),), "names": STATE},
    "action": {"dtype": "float32", "shape": (len(ACTION),), "names": ACTION},
    **{f"observation.images.{k}": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
       for k in CAMS},
}
JAW_MAX = 0.04  # jaw slide range (m per jaw): gripper 100 = fully open


def state_action(m, d):
    state, action = [], []
    for side in "LR":
        qadr, _, act, gact = S.idx(m, side)
        jaw = d.qpos[m.joint(f"{side}/jaw_a").qposadr[0]]
        state += [*np.degrees(d.qpos[qadr]), 100 * jaw / JAW_MAX, d.actuator_force[gact]]
        action += [*np.degrees(d.ctrl[act]), 100 * d.ctrl[gact] / JAW_MAX]
    return np.array(state, np.float32), np.array(action, np.float32)


class Recorder:
    """fold_episode record callback: a frame every 1/FPS s of sim time."""

    def __init__(self, m):
        self.frames, self.next_t = [], None
        self.r = mujoco.Renderer(m, H, W)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    def __call__(self, m, d, i):
        if self.next_t is None:
            self.next_t = d.time
        if d.time + 1e-9 < self.next_t:
            return
        self.next_t += 1 / FPS
        state, action = state_action(m, d)
        frame = {"observation.state": state, "action": action, "task": TASK}
        for key, cam in CAMS.items():
            self.r.update_scene(d, camera=cam)
            frame[f"observation.images.{key}"] = self.r.render().copy()
        self.frames.append(frame)


def progress(res):
    """Episode label, per decision 0007: 1 success, 0.5 folded, 0.25 the fold ran to the end, 0 otherwise."""
    return 1.0 if res.get("success") else 0.5 if res.get("folded") else 0.25 if res.get("ok") else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--name", default="towel40_v0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    S.set_garment(0.40)
    root = T.OUT / "data" / args.name
    ds = LeRobotDataset.create(repo_id=f"local/{args.name}", fps=FPS, features=FEATURES, root=root,
                               robot_type="bi_humanarm", use_videos=True)
    rng = np.random.default_rng(args.seed)
    labels = []
    for i in range(args.n):
        towel = (float(rng.uniform(-0.02, 0.0)), float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-8, 8)))
        t0 = time.perf_counter()
        m, d = S.build(material="thick", towel=towel)
        S.hold(m, d, 0.6)  # settle: environment reset, not recorded
        rec = Recorder(m)
        try:
            res = S.fold_episode(m, d, towel[2], rec)
        finally:
            rec.r.close()
        label = {"trial": i, "seed": args.seed, "towel": towel, "frames": len(rec.frames), "progress": progress(res),
                 "sim_render_s": time.perf_counter() - t0, **res}
        if rec.frames:
            for f in rec.frames:
                ds.add_frame(f)
            ds.save_episode()
            label["episode_index"] = ds.meta.total_episodes - 1
        labels.append(label)
        with open(root / "sim_labels.jsonl", "a") as fh:  # appended per episode, so a stopped run keeps its labels
            fh.write(json.dumps(label, default=float) + "\n")
        print(f"trial {i} towel dx {towel[0] * 100:+.1f} dy {towel[1] * 100:+.1f} cm yaw {towel[2]:+.1f}: "
              f"progress {label['progress']}, fold err {res.get('fold_err_cm', float('nan')):.1f} cm, drift {res.get('drift_cm', float('nan')):.1f} cm, "
              f"{len(rec.frames)} frames, {label['sim_render_s']:.0f} s  {res.get('reason', res.get('note', ''))}", flush=True)
    ds.finalize()
    print(f"{len(labels)} episodes in {root}; success {sum(x['progress'] == 1 for x in labels)}/{args.n}")


if __name__ == "__main__":
    main()
