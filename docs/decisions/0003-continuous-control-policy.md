# 0003: Continuous-control policies (ACT, then SmolVLA, then π0.5)

**Status:** accepted, 2026-12-12

**Decision:** the policy outputs continuous joint actions. It does not choose SpeedFolding-style pick-and-place primitives. The model order is:

1. ACT
2. SmolVLA
3. π0.5 LoRA

Each model must beat the previous one on the same 50 held-out trials (raised from 10 on 2026-12-12: fold outcomes swing with sub-millimetre changes in towel position, so 10 trials are anecdotes; evaluation plan in [spike/README](../../spike/README.md)). Training uses scripted sim demos (waypoints interpolated into smooth trajectories), plus real demos later.

**Why:** these policies can do moves that do not fit a primitive template, and learning them is a project goal.

**Update, 2026-12-12: imitation first, reinforcement learning later (the "mix").**
- Imitation learning copies the demos. It generalizes to nearby situations and corrects itself in closed loop from the cameras, but it cannot invent a better strategy than the demos show.
- So the scripted expert must be good: about 70–80% fold success. Its demos include "retry after a missed grasp" and more than one strategy (A push, B pull toward the robot).
- Only successful demos are kept for training.
- Reinforcement learning in sim, starting from the imitation policy, is a later research step. Its form follows the LeHome winner: advantage-weighted resampling of the policy's own rollouts, not PPO ([0007](0007-lessons-from-lehome-winner.md)). That is where the model could find a better method than the script. It needs much faster cloth simulation than the current ~1× real time on the laptop CPU.

**Model order, revisited the same day:**
- **ACT** trains on a single strategy first (B). ACT tends to average between very different demos, and averaging "push" with "pull" makes no sense.
- **SmolVLA** comes next, for mixed strategies. It is pretrained on community SO-100 data (single arm, 30 fps, top and wrist cameras; corrected 2026-12-12, see [research](../research/vla-model-choice.md)), and its flow-matching action head can represent several distinct ways of doing a task.
- **π0.5** comes only if SmolVLA plateaus, and only once there is a GPU to run it on the real robot. The laptop has none.

**Decided later on 2026-12-12** (see [vla-model-choice](../research/vla-model-choice.md)):
- **The third model is X-VLA-0.9B, not π0.5.** X-VLA is native in LeRobot, has an `so101_bimanual` mode, and has the strongest open folding result. π0.5 cannot run on the laptop.
- **SmolVLA starts from the general `lerobot/smolvla_base`, not from a LeHome folding checkpoint** (user's choice). The LeHome checkpoints lean on wrist cameras, which we leave out. Comparing against ACT (from scratch) tells us whether pretraining still helps with our head-only cameras.
- **Demos are recorded at 30 fps**, matching SmolVLA's pretraining and the LeHome data. This costs about 3× the rendering time of 10 fps.

**Rejected:** SpeedFolding-style primitives. They need fewer demos and transfer more easily from sim, but they do not cover the goal of learning VLAs.

**Risk:** continuous policies learn the fine motion of grasping, which is exactly where cloth simulation is weakest. This makes [0005](0005-grasp-modelling.md) critical.

**Hardware limit:** a dynamic fling is out. The SO-101 reaches about 0.35 m and FlingBot needs a 0.7 m stroke, so use quasi-static moves only.
