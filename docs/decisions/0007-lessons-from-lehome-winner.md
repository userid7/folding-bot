# 0007: Lessons taken from the LeHome 2026 winning solution

**Status:** accepted, 2026-12-12

**Source:** Larchenko, "Learning to Fold", [arXiv 2606.27163](https://arxiv.org/abs/2606.27163) v3. It placed 1st in sim and 2nd on the real robot, with bimanual SO-101 garment folding. Summary in [vla-model-choice](../research/vla-model-choice.md). The paper has no ablations, so each lesson below is an engineering choice that worked for them, not a measured effect.

## Taken

| Their practice | Our version | When |
|---|---|---|
| Reward = 1 for a full fold, 0.5 for a mid-fold checkpoint, binary return | `score()` gets a progress level: grasped and lifted, folded (depth < 60%), success (corners < 3 cm). The same numbers label demos now and rewards later | Now, with the demo recorder |
| RL as **advantage-weighted sampling** of the policy's own rollouts (AWR through the data sampler), not PPO | Our "practice loop": the policy folds in sim, and every frame is resampled by how much it helped. This replaces our plan to keep only successes. It is a few lines in the data loader | After the first SmolVLA |
| An async loop over the Hugging Face Hub: one trainer, any number of rollout workers | The trainer runs on Colab (L4). Rollout workers run on the laptop and on Colab CPU. Both sides sync checkpoints and episodes through a private HF dataset | With the practice loop |
| A success head on the policy acts as the value function | Deferred. It needs a model change; first try the advantage from our scripted progress levels | Later |
| Rollouts are the main data source (~12,500 episodes vs a small scripted set) | Expect scripted demos to be a warm-up only. Size demo generation for hundreds, and plan practice rollouts for thousands | Planning |
| **No RL on the real robot.** DAgger instead: foot-pedal takeovers, 471 episodes, frames weighted up near interventions | Real phase = DAgger with the leader arms plus a foot switch (about $5). Add a foot switch to the Phase 2 budget | After the hardware gate |
| Heavy visual augmentation for sim-to-real: per-camera jitter, state noise, random camera dropout | Turn on colour jitter and blur from the first training run. Camera dropout fits us well: one eye can drop and the other still carries the scene | First training run |
| Start the real phase from a late-but-not-latest sim checkpoint | Keep every sim checkpoint and pick the real-phase start by a quick real test | Real phase |
| LeRobot 0.4.x silently changed SO-101 joint state from normalized to degrees and skewed joints ~10% | The recorder writes degrees and records the LeRobot version in the dataset metadata. Add one check: a known pose reads the same in sim and on the real arm | Recorder; first real calibration |
| "I would have scored higher focusing on clean completions of easy initial states" | Supports our stages (towel first, from a near-flat start) and success-filtered demos | Already the plan |

## Not taken

- **Best-of-N candidate selection** and **classifier-free guidance on advantage**. The author found the head's predicted success had "effectively zero" correlation with outcomes, and both are inference-time cost we cannot afford on the laptop.
- **π0.5 base and their architecture tweaks.** These are out of reach on our compute (they used one H200 plus RTX PRO 6000 rollout machines for about three months). See [0003](0003-continuous-control-policy.md).
- **Wrist cameras.** They used top plus two wrists; we stay head-only ([0004](0004-perception.md)). Our setup is therefore harder than the one shown to work. If head-only plateaus, the first thing to test is adding a wrist camera in sim (setup A).

## Our scale vs theirs (inference)

They kept about 12,500 sim rollouts at about 30 s each. At our estimated ~45 s per rendered episode on the laptop, 12,500 rollouts is about 6.5 days of one laptop. So a full-scale practice loop is out. A loop of about 1,000 rollouts (about 12 hours) is feasible, and its effect is unknown.
