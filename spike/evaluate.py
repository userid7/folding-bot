"""Run a policy in the sim on held-out towels and score it (spike README, "Evaluation plan").

The policy gets only what the real robot will have: the head stereo pair and the 12 joint readings, at 30 fps.
Its 12 actions (degrees, gripper 0-100, record.py units) become the arms' position targets until the next frame.

  python spike/evaluate.py checkpoint <path or hub id> [--n 50]   # a trained LeRobot policy (ACT, SmolVLA, ...)
  python spike/evaluate.py replay <dataset dir> [--episodes 0 1]   # play a recorded episode's actions back open-loop:
                                                                   # checks the unit round-trip with no training
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import fold as F
import record as R
import towel as T

SECONDS = 25.0  # time limit per episode; scripted folds take ~11-18 s


def to_ctrl(m, d, action):
    """record.joints() inverted: 12 values (degrees, gripper 0-100) -> arm and gripper position targets."""
    for i, prefix in enumerate(("left/", "right/")):
        _, _, act, gact = T.arm_idx(m, prefix)
        a = action[6 * i:6 * i + 6]
        lo, hi = m.jnt_range[m.joint(prefix + "gripper").id]
        d.ctrl[act] = np.radians(a[:5])
        d.ctrl[gact] = lo + np.clip(a[5], 0, 100) / 100 * (hi - lo)


def episode(policy, dx, cloth, head="ego", save=None):
    """One episode on a towel shifted dx. Returns the fold score plus 'blew_up'."""
    T.TOWEL_X, saved = T.TOWEL_X + dx, T.TOWEL_X
    T.CLOTH, saved_cloth = cloth, T.CLOTH
    try:
        m, d = T.build(15, passive=True, friction=1.5, ridge="fold_far", head=head)
    finally:
        T.TOWEL_X, T.CLOTH = saved, saved_cloth
    for _ in range(500):  # same reset as fold.fold_trial
        mujoco.mj_step(m, d)
    c = F.corners(d.flexvert_xpos)
    r = mujoco.Renderer(m, R.H, R.W)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    policy.reset()
    steps_per_frame = round(1 / R.FPS / m.opt.timestep)
    blew_up, frames = False, []
    for k in range(int(SECONDS * R.FPS)):
        obs = {"observation.state": R.joints(m, d, "qpos")}
        for key, cam in R.CAMS.items():
            r.update_scene(d, camera=cam)
            obs[f"observation.images.{key}"] = r.render().copy()
        if save and k % (3 * R.FPS) == 0:
            frames.append(np.hstack([obs["observation.images.left_eye"], obs["observation.images.right_eye"]]))
        action = policy(obs)
        if action is None:  # replay ran out of recorded actions
            break
        to_ctrl(m, d, action)
        for _ in range(steps_per_frame):
            mujoco.mj_step(m, d)
        if not T.healthy(d):
            blew_up = True
            break
    r.close()
    if save and frames:
        from PIL import Image  # noqa: PLC0415
        Image.fromarray(np.vstack(frames)).save(save)
    return {**F.score(d.flexvert_xpos, c), "blew_up": blew_up, "frames": k + 1}


class Replay:
    """A recorded episode's actions, played back at 30 fps with no feedback."""

    def __init__(self, root, index):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
        ds = LeRobotDataset(f"local/{Path(root).name}", root=root, episodes=[index])
        self.actions = np.stack([ds.hf_dataset[i]["action"].numpy() for i in range(len(ds.hf_dataset))])

    def reset(self):
        self.k = 0

    def __call__(self, obs):
        if self.k >= len(self.actions):
            return None
        self.k += 1
        return self.actions[self.k - 1]


class Checkpoint:
    """A trained LeRobot policy, with its saved pre/post-processors (normalization lives there)."""

    def __init__(self, path):
        import torch  # noqa: PLC0415
        from lerobot.common.control_utils import predict_action  # noqa: PLC0415
        from lerobot.configs import PreTrainedConfig  # noqa: PLC0415
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: PLC0415
        cfg = PreTrainedConfig.from_pretrained(path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg.device = self.device.type
        self.policy = get_policy_class(cfg.type).from_pretrained(path).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=path)
        self.predict = predict_action

    def reset(self):
        self.policy.reset()  # clears ACT's action queue between episodes

    def __call__(self, obs):
        a = self.predict(obs, self.policy, self.device, self.pre, self.post, use_amp=False, task=R.TASK,
                         robot_type="bi_so_follower")
        return np.asarray(a.cpu(), dtype=np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["checkpoint", "replay"])
    ap.add_argument("path")
    ap.add_argument("--n", type=int, default=50, help="held-out towels (checkpoint)")
    ap.add_argument("--episodes", type=int, nargs="*", default=[0], help="dataset episodes (replay)")
    ap.add_argument("--head", default="ego")
    ap.add_argument("--cloth", default="soft", choices=list(F.CLOTHS))
    ap.add_argument("--out", default=None, help="results .jsonl (default: spike/out/eval_<name>.jsonl)")
    args = ap.parse_args()

    name = Path(args.path).name
    out = Path(args.out or T.OUT / f"eval_{args.kind}_{name}.jsonl")
    if args.kind == "replay":
        labels = {x.get("episode_index"): x for x in map(json.loads, open(Path(args.path) / "sim_labels.jsonl"))}
        jobs = [(Replay(args.path, e), labels[e]["dx"], e) for e in args.episodes]
    else:
        policy = Checkpoint(args.path)
        dxs = np.random.default_rng(1).uniform(-0.01, 0.01, args.n)  # held out: demos and search use seed 0
        jobs = [(policy, float(dx), i) for i, dx in enumerate(dxs)]
    rows = []
    for policy, dx, i in jobs:
        t = time.perf_counter()
        res = episode(policy, dx, F.CLOTHS[args.cloth], args.head, save=T.OUT / f"eval_{name}_{i}.png" if i < 3 else None)
        row = {"i": i, "dx": dx, "cloth": args.cloth, "seconds": round(time.perf_counter() - t), **res}
        if args.kind == "replay":
            row["recorded"] = {k: labels[i].get(k) for k in ("success", "folded", "corner_err_cm")}
        rows.append(row)
        print(json.dumps(row, default=float), flush=True)
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=float) + "\n")
    n = len(rows)
    print(f"{name}: success {sum(r['success'] for r in rows)}/{n}, folded {sum(r['folded'] for r in rows)}/{n}, "
          f"blew up {sum(r['blew_up'] for r in rows)}/{n} -> {out}")


if __name__ == "__main__":
    main()
