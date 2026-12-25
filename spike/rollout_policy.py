"""Let a trained policy fold the 40 cm towel in the sim: score each try and save it as a LeRobot dataset.

Same features, labels and towel placements as record_arm.py, so the tries can be filtered and added to the next
training round (the model's own successes, decision 0007's practice loop). With --seed different from the
recording seeds the placements are new to the policy.

Usage: python spike/rollout_policy.py CHECKPOINT N [--name eval_v0] [--seed 1000] [--seconds 16]
  CHECKPOINT: a lerobot-train output, e.g. outputs/train/act_towel40/checkpoints/last/pretrained_model
"""
import argparse
import json
import time

import mujoco
import numpy as np
import torch
from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

import arm_scene as S
import record_arm as R
import towel as T


def episode(m, d, policy, pre, post, device, seconds, rend):
    """Run the policy at R.FPS for `seconds` of sim time. Returns (frames, healthy to the end)."""
    policy.reset()
    sub = round(1 / R.FPS / m.opt.timestep)
    frames = []
    for _ in range(int(seconds * R.FPS)):
        state, _ = R.state_action(m, d)
        obs = {"observation.state": state}
        for key, cam in R.CAMS.items():
            rend.update_scene(d, camera=cam)
            obs[f"observation.images.{key}"] = rend.render().copy()
        act = predict_action(obs, policy, device, pre, post, use_amp=False, task=R.TASK, robot_type="bi_humanarm")
        act = act.squeeze(0).cpu().numpy() if torch.is_tensor(act) else np.asarray(act)
        for k, side in enumerate("LR"):
            _, _, a, g = S.idx(m, side)
            d.ctrl[a] = np.radians(act[7 * k:7 * k + 6])
            d.ctrl[g] = act[7 * k + 6] / 100 * R.JAW_MAX
        frames.append({**obs, "action": np.asarray(act, np.float32), "task": R.TASK})
        for _ in range(sub):
            mujoco.mj_step(m, d)
        if not S.healthy(d):
            return frames, False
    return frames, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("n", type=int)
    ap.add_argument("--name", default="eval_v0")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--seconds", type=float, default=16.0)  # scripted demos run ~15 s
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint)
    cfg.device = str(device)
    policy = get_policy_class(cfg.type).from_pretrained(args.checkpoint, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=args.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": str(device)}})

    S.set_garment(0.40)
    root = T.OUT / "data" / args.name
    ds = LeRobotDataset.create(repo_id=f"local/{args.name}", fps=R.FPS, features=R.FEATURES, root=root,
                               robot_type="bi_humanarm", use_videos=True)
    rng = np.random.default_rng(args.seed)
    labels = []
    for i in range(args.n):
        towel = (float(rng.uniform(-0.02, 0.0)), float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-8, 8)))
        t0 = time.perf_counter()
        m, d = S.build(material="thick", towel=towel)
        S.hold(m, d, 0.6)
        v0 = d.flexvert_xpos.copy()
        rend = mujoco.Renderer(m, R.H, R.W)
        rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        rend.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        try:
            frames, ok = episode(m, d, policy, pre, post, device, args.seconds, rend)
        finally:
            rend.close()
        res = {"ok": True, **S.fold_score(v0, d.flexvert_xpos, towel[2])} if ok else \
              {"ok": False, "reason": f"unhealthy: {S.why_unhealthy(m, d)}"}
        label = {"trial": i, "seed": args.seed, "towel": towel, "frames": len(frames), "progress": R.progress(res),
                 "sim_render_s": time.perf_counter() - t0, "checkpoint": args.checkpoint, **res}
        for f in frames:
            ds.add_frame(f)
        ds.save_episode()
        label["episode_index"] = ds.meta.total_episodes - 1
        labels.append(label)
        with open(root / "sim_labels.jsonl", "a") as fh:
            fh.write(json.dumps(label, default=float) + "\n")
        print(f"try {i} towel dx {towel[0] * 100:+.1f} dy {towel[1] * 100:+.1f} cm yaw {towel[2]:+.1f}: "
              f"progress {label['progress']}, fold err {res.get('fold_err_cm', float('nan')):.1f} cm, drift {res.get('drift_cm', float('nan')):.1f} cm, "
              f"{label['sim_render_s']:.0f} s  {res.get('reason', res.get('note', ''))[:80]}", flush=True)
    ds.finalize()
    print(f"{len(labels)} tries in {root}; success {sum(x['progress'] == 1 for x in labels)}/{args.n}")


if __name__ == "__main__":
    main()
