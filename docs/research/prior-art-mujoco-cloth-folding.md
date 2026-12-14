# Prior art: cloth folding in MuJoCo (Hietala et al. 2022, bimanual-fold, RoboManipBaselines) (as of 2026-12-12)

Scope: two prior works that overlap with our plan, read from primary sources. The plan: two SO-101 arms, MuJoCo 4.1 flex cloth on a laptop CPU, a fixed overhead stereo head, imitation policies (ACT, SmolVLA, π0.5) on scripted sim demos, plus real-cloth calibration and grasp modelling instead of large compute. Every claim links to a primary source: the paper PDF, repo source files, READMEs and the GitHub API. "Unverified" means I could not confirm it from a primary source. "Inference" marks my own conclusion. "Claim" marks something a repo asserts about itself without independent evidence. Nothing from either repo was installed or run.

Companion docs: [cloth-folding-robot-landscape.md](cloth-folding-robot-landscape.md), [mujoco-garment-feasibility.md](mujoco-garment-feasibility.md), [spike/README.md](../../spike/README.md).

## TL;DR

- **Hietala et al. (IROS 2022) is the closest *published* sim-to-real cloth result in MuJoCo, and it is small.**
  - One Franka Panda folds a square cloth sideways in one dynamic motion. The cloth starts already attached to the gripper, so there is no grasping in sim or on the real robot.
  - Training was SAC + HER on 100×100 grayscale images, with an asymmetric critic that sees privileged cloth state.
  - The cloth was a 9×9 (81-body) MuJoCo `composite` grid, 0.2 m wide. That element no longer exists: grid composites were removed in 3.3.0 and the whole `composite` element in 4.0.0.
  - The real results are corner-distance errors, 10 trials per fabric per method on 3 fabrics. **The paper gives no real success rate** ([arXiv 2109.04771](https://arxiv.org/abs/2109.04771), [repo](https://github.com/hietalajulius/dynamic-cloth-folding)).
- **Its one idea worth copying is the dynamics DR.** They did not randomize cloth parameters uniformly. They sampled candidate parameter sets, replayed a *real* demo trajectory in sim, kept the top M = 20 sets by reward, and randomized among those per episode ([paper §IV-B](https://arxiv.org/abs/2109.04771)). That is a cheap form of "calibrate from real cloth", and it is exactly our research question.
  - **Caveat (from their data):** the 18 kept sets in `model_params.csv` still span friction 0.03–9.7 and every solref time constant over 0.011–0.05 s. One trajectory did not pin those parameters down ([model_params.csv](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/data/model_params.csv)).
- **bimanual-fold (Gaelium) is a one-week-old, very active, agent-driven project.** It has extensive sim infrastructure and **no trained policy and no real-robot result**.
  - It claims a sim-only T-shirt folding policy on two AM-ARM200 arms with one ZED Mini ([README](https://github.com/Gaelium/bimanual-fold/blob/main/README.md)).
  - What exists: a MuJoCo **3.7.0** `flexcomp` T-shirt of about 1,500 vertices, attachment (weld-style) grasps with miss and slip noise, a scripted expert, stereo-depth and calibration code, and 2,383 tests ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md), [journal 2026-12-08](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-08.md)).
  - Its own records say: the expert folds 194/200 with floating grippers but **0/50 on the full arms**, because the arms cannot reach. Expert v2 on full arms **fails its gate at 0/10** ([open PR #42](https://github.com/Gaelium/bimanual-fold/pull/42)). The student pipeline is "built and tested, **no student trained**". The real loop has run on mock arms only ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)).
  - "Simulo" is the author's own simulator app in a `robot-sim` repo that is **not public** (GitHub API: 404).
- **Do not fork bimanual-fold. Cherry-pick a few ideas and small files (MIT).** Its scene does not run on MuJoCo 4.1 as written: it uses `implicitfast` with flex elasticity, which raises a runtime error since 3.13.0 ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)). It is built around a 52 cm, 6+1 DoF arm, a Mac M5 Pro, a private simulator and a step-primitive policy, not continuous-control IL. See [§3](#3-could-we-continue-from-bimanual-fold).
- **RoboManipBaselines `MujocoUR5eCloth`** is a "roll up the cloth" task, not folding. It uses a 9×7 `composite` grid with one edge welded to a board, pins `mujoco==3.1.6`, and has 30 and 100 SpaceMouse-teleoperated demos (BSD-2) ([env XML](https://github.com/isri-aist/RoboManipBaselines/blob/master/robo_manip_baselines/envs/assets/mujoco/envs/ur5e/env_ur5e_cloth.xml), [dataset list](https://github.com/isri-aist/RoboManipBaselines/blob/master/doc/dataset_list.md)).

**What this changes for our plan:**

1. **Make Hietala's demo-filtered dynamics DR the calibration baseline.** Sample flex parameters, replay the phone-video motion in sim, keep the top ~20 sets by fit, and randomize among them. Then, as the research step, compare it with a single best-fit calibration and with wide uniform DR. Expect friction and damping to stay unidentified from video alone; their data shows exactly that.
2. **Adopt these DR ranges as the starting set** (sources in §1.4 and §2.5):
   - **Visual, per episode:** RGB shift ±15/255; brightness and contrast jitter; colour jitter 0.2 on brightness, contrast, saturation and hue; blur kernel 3–7; each with p = 0.5. Camera look-at ±3 cm, fovy ±5%, position and rotation perturbed. Lights randomized. Cloth textures drawn from photos of the real cloths.
   - **Observation delay:** a Gaussian delay within the policy period (their mean 0.5, std 0.5 of the period, clipped).
   - **Grasp:** miss 0–30%, slip 0–30% per grasp (bimanual-fold's priors, unverified until a real grasp test).
   - **Cloth priors, if we ever do T-shirts:** cotton jersey areal density 0.12–0.23 kg/m², bending length 6–19 mm, cloth–table friction 0.24–0.88, cloth–cloth 0.27–0.53 ([material_priors.json](https://github.com/Gaelium/bimanual-fold/blob/main/models/cloth/material_priors.json)). Towel values have to come from our own calibration.
3. **Calibration acceptance test:** use bimanual-fold's real-fit bar as a starting point: hang sag within 1.5 cm RMS and bending length within 20% ([report, Gate B real fit](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)). Nobody has run it yet, so it is a proposal, not a validated threshold.
4. **Demo generation:** a scripted expert that reads privileged sim state, with a policy that only sees images. This is Hietala's asymmetric actor-critic recast as imitation, and bimanual-fold's expert-plus-student plan. Add an auxiliary keypoint-prediction head to ACT, as Hietala did (corner loss weight 0.001, [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md)).
5. **Grasp modelling:** keep our friction grasp as the research variable, and add bimanual-fold's attachment model as the control: catch vertices inside the jaw volume, gather them toward the jaw centre, and add miss and slip noise ([grasp.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/grasp.py)). Comparing friction, attachment and attachment with noise is a clean ablation for the research question (inference).
6. **Things to avoid:**
   - **Full-arm reach.** bimanual-fold died at the full-arm step because its 52 cm arms could not reach. Our 0.34 m SO-101s on a 0.3 m towel must be checked per demo with IK before generating data.
   - **Frictionless cloth–cloth contact.** It cut their fold rate: 350/1,000 versus 749/1,000 with friction.
   - **`implicitfast` with flex.** It errors since MuJoCo 3.13.
   - **Garment-scale meshes on CPU:** 228 s of wall time per full-arm step and 3.2 GB per worker on an M5 Pro.
   - **Process overhead** that outweighs results.

## 1. Hietala et al., "Learning Visual Feedback Control for Dynamic Cloth Folding" (IROS 2022)

Sources: paper PDF v3 ([arXiv 2109.04771](https://arxiv.org/abs/2109.04771)), official repo [hietalajulius/dynamic-cloth-folding](https://github.com/hietalajulius/dynamic-cloth-folding) (MIT, 34 stars, last push 2022-10-24 per the GitHub API), project site ([Google Sites](https://sites.google.com/view/dynamic-cloth-folding/home)). The mirror [yl-wang996/dynamic-cloth-folding](https://github.com/yl-wang996/dynamic-cloth-folding) is a fork of the official repo (GitHub API `parent`), made in 2023-01, with 0 stars. The site links an older name, `hietalajulius/clothmanip`, which now redirects (HTTP 301).

### 1.1 Setup

| Item | What they did | Source |
|---|---|---|
| Task | Dynamic sideways fold of a flat square cloth by **one** arm. One corner (p1) is grasped; the other corner (p0) must land by inertia. "we assume that the cloth starts from a grasped state" | [paper §III-B](https://arxiv.org/abs/2109.04771) |
| Robot | Franka Emika Panda, ROS | [paper §V-C](https://arxiv.org/abs/2109.04771) |
| Controller | Operational Space Control (OSC), the *same* controller in sim and real, C++ with a pybind11 binding. "should work for any 7DOF robot" | [paper §IV-B](https://arxiv.org/abs/2109.04771), [osc-controller-binding README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/osc-controller-binding/README.md) |
| Action space | Δ end-effector *position* (3D), scaled to [−0.03, 0.03] m per step. Target x_{t+1} = x_t + a_t, then a low-pass filter between policy steps, x_d ← λ·x_{t+1} + (1−λ)·x_d with λ = `--filter` 0.03. No orientation, no gripper | [paper §IV-B, §V-B](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py) |
| Rates | Policy 10 Hz, OSC and sim 100 Hz (timestep 0.01 s). Paper: episode of 250 sim steps. README default `--max-path-length 50` policy steps (discrepancy, unexplained) | [paper §V-B](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Policy observation | **100×100 grayscale image** (centre crop, then grayscale), plus the previous action and the goal. Frame stack 1 by default | [paper §IV-A](https://arxiv.org/abs/2109.04771), [cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py) |
| Auxiliary output | Predicted image-plane positions of cloth corners. Used only as a training loss (`--corner-prediction-loss-coef` 0.001), following Matas et al. 2018 | [paper eq. 3](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Critic observation | Privileged: positions and velocities of C = 8 cloth points, plus goal and action (asymmetric actor-critic) | [paper §IV-A](https://arxiv.org/abs/2109.04771) |
| Network | CNN encoder, then FC layers (README: 5 × 512 for policy and value). PyTorch inference under 20 ms | [paper §V-C](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Camera | Real: RealSense D435 at 300 fps (25–39 ms latency); the latest frame is fed at 10 Hz. Sim camera "tuned to approximately match the Realsense D435"; `small` config is an 848×100 strip with fovy 13–15° | [paper §V-C](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [general_utils.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/general_utils.py) |

### 1.2 Cloth model in MuJoCo

- **`composite type="grid" count="9 9 1"`**: 81 sphere bodies joined by `main` joints and `main` and `shear` tendons, rendered with a `skin` ([arena.xml](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/mujoco_templates/arena.xml)). The paper calls it "a 2D grid of bodies connected via a spring-damper system" ([§IV-A](https://arxiv.org/abs/2109.04771)).
- **Size:** `--cloth-size` default 0.2 m. Spacing = (cloth_size − 2·geom_size)/8, about 2.3 cm ([README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py)). The real cloth sizes are not stated in the paper (unverified).
- **Parameters:** the `solref`/`solimp` of joints, both tendon kinds and the geoms, plus geom size, friction (condim 4), `impratio` and cone type are template variables ([mujoco_model_kwargs.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/mujoco_model_kwargs.py)). Base values include joint solref (0.03, 1.016), main tendon solref (0.01, 0.98), geom size 0.011, friction 0.05 and impratio 20 (same file).
- **The grasp is kinematic.** The corner body `B8_8` becomes a mocap body with its joints removed, and each step its mocap position is set to the gripper geom position ([cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py), `add_mocap_to_xml`). This is the same "weld" shortcut GarmentLab uses ([feasibility doc §1.2](mujoco-garment-feasibility.md)).
- **Stack:** `mujoco-py` on MuJoCo 2.1 (`mujoco210`), forks of robosuite and rlkit, CUDA 11.6. Tested on Ubuntu 22.04 with a laptop RTX 3050 Ti ([README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [.gitmodules](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/.gitmodules)). mujoco-py "does not support versions of MuJoCo after 2.1.0" and is deprecated ([mujoco-py README](https://github.com/openai/mujoco-py)).

### 1.3 Learning

| Item | Value | Source |
|---|---|---|
| Algorithm | SAC + Hindsight Experience Replay (HER relabel 0.8), demonstrations in the replay buffer | [paper §IV-A](https://arxiv.org/abs/2109.04771), [train.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/train.py), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Demos | **One** real demo trajectory (24 Δ-position rows in `demos.csv`) with N(0, 0.005) noise added. "About 10% of the trajectories" added to the buffer are real successful demos | [paper §V-B](https://arxiv.org/abs/2109.04771), [demos.csv](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/data/demos.csv) |
| Budget | Paper: 100 epochs × 10⁴ env steps = **about 1M env steps**, 1,000 gradient steps per cycle, buffer 10⁵, batch 256. README defaults (20 cycles × 1,000 steps per epoch) imply about 2M (discrepancy) | [paper §V-B](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Compute | Wall-clock training time and the hardware used for the paper runs: **not reported** (unverified). The README's test machine is a laptop RTX 3050 Ti | [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md) |
| Seeds | 5 seeds per method in sim | [paper §VI-A](https://arxiv.org/abs/2109.04771) |

### 1.4 Domain randomization, exactly

**Dynamics** (`--dynamics-randomization 1`):

1. Sample cloth parameter sets uniformly. The candidate ranges in code: solimp low and high 0.98–0.9999, solimp width 0.01–0.03, solref time constant 0.01–0.05 s and damping ratio 0.98–1.016 (each for joints, main tendons, shear tendons and geoms), geom size 0.008–0.011, friction 0.01–10, impratio 1–40, cone pyramidal or elliptic ([mujoco_model_kwargs.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/mujoco_model_kwargs.py)).
2. Replay the real demo trajectories under each set, and keep the top M by cumulative reward. The paper says M = 20 ([§IV-B, §V-B](https://arxiv.org/abs/2109.04771)).
3. Per episode, pick one kept set at random ([cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py), `get_model_kwargs`).

The released `model_params.csv` holds **18 sets**. Their spread: friction **0.027–9.68**, geom size 0.0012–0.0105 (outside the code's candidate range, so these were made by an earlier range; unverified), impratio 8.8–39, every solref time constant 0.011–0.049 s, both cone types ([model_params.csv](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/data/model_params.csv)). The code samples `randint(0, rows−1)`, which never picks the last row ([cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py)); that looks like a minor bug (inference). The paper: these sets "do not necessarily match the real-world cloth dynamics" ([§IV-B](https://arxiv.org/abs/2109.04771)).

**Visual and sensing** (all on by default, [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [cloth_env.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/env/cloth_env.py), [general_utils.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/general_utils.py)):

| Parameter | Range |
|---|---|
| Cloth material | One of 10: photo textures of the real cloths (bath, kitchen, wipe, white, blue, orange) or a procedural texture |
| Procedural textures (cloth, table, floor, robot) | builtin gradient, checker or flat; mark none, edge, cross or random; RGB 0–1 (0–0.9 for table and floor); size 1–1000; repeat 1–100 |
| Camera | Position perturbation 0.2, rotation 0.75, fovy 0.05 (robosuite `DomainRandomizationWrapper` sizes). Fovy 13–15° (small config) |
| Look-at point | ±3 cm around the cloth centre |
| Lights | Position, direction, specular, ambient and diffuse, each with a perturbation of 0.99; random on/off |
| Image augmentation (albumentations, each p = 0.5) | RGBShift ±15; RandomBrightnessContrast; Blur ≤ 7; ColorJitter 0.2/0.2/0.2/0.2; GaussianBlur 3–7 |
| Observation delay | The capture substep is drawn from N(0.5, 0.5) of the policy interval, clipped |
| Goal noise | ±3 cm (`--goal-noise 0.03`); paper: goal "sampled within 2cm" |

### 1.5 Reward and success

- **Metric:** d_sum = Σ‖p_i − g_i‖ over the grasped and non-grasped corner ([paper eq. 2](https://arxiv.org/abs/2109.04771)).
- **Reward:** sparse −1 on failure. On success, a dense bonus that scales linearly with how far inside the threshold each constraint is. Code: `success_reward` 0 plus up to `extra_reward` 1 ([reward_calculation.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/reward_calculation.py)).
- **Thresholds:** the paper uses δ = 4 cm, held for 100 steps. The code default is `--success-distance 0.05`, with `max_close_steps` 10. The `sideways` task checks 6 cloth points ([paper §V-B](https://arxiv.org/abs/2109.04771), [README](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/README.md), [task_definitions.py](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/utils/task_definitions.py)).

### 1.6 Real-world results

- **Fabrics:** blue cotton 400 g/m², white cotton 345 g/m², orange polyester 135 g/m² ([paper Table I](https://arxiv.org/abs/2109.04771)).
- **Trials:** 10 per fabric per policy, 3 policies, so 90 trials. Each trial starts with the cloth "attached to the robot's end-effector", from a fixed joint configuration. Grasping, camera configuration and lighting were "kept fixed" ([paper §V-C](https://arxiv.org/abs/2109.04771)).
- **What is reported:**
  - **No success rate.** The results are d_sum distributions (Fig. 5) and Mann-Whitney p-values. Ours beats Fixed and Visual on every fabric, p ≤ 9·10⁻³ ([paper Table II](https://arxiv.org/abs/2109.04771)).
  - The project site captions example end states: Ours 0.3, 0.7 and 1.4 cm; Visual 1.1, 2.5 and 2.9 cm; Fixed 5.5, 4.2 and 2.6 cm. The metric is undefined there ([site](https://sites.google.com/view/dynamic-cloth-folding/home)).
- **Real data:** **no real RL exploration or fine-tuning** ("without any exploration in the real world"). Real data does enter training in two ways: the real demo(s) select the dynamics parameter sets, and about 10% of the replay-buffer demos are real ([paper §I, §IV-B, §V-B](https://arxiv.org/abs/2109.04771)).
- **Baselines:**
  - *Fixed*: the best sim trajectory from a state-based policy, replayed open-loop.
  - *Visual*: the same as theirs but with no dynamics DR. It is "comparable or worse" than Fixed except on the white cloth ([paper §VI-B](https://arxiv.org/abs/2109.04771)).

### 1.7 Failure modes they report

- **Sensitivity:** "quite sensitive to the lighting conditions and camera position, despite the domain randomization" ([paper §VI-B](https://arxiv.org/abs/2109.04771)).
- **Variance:** higher for the image-based policies, attributed to environment noise (same).
- **Accuracy cost of images:** in sim, image policies end with about 2× the corner error of state-based ones (state-based: 2–4 cm) ([paper §VI-A](https://arxiv.org/abs/2109.04771)).
- **No feedback:** open-loop trajectories overshoot the non-grasped corner past its goal ([paper §VI-B](https://arxiv.org/abs/2109.04771)).
- **Scope gaps:** grasping is omitted entirely, and the frame rate is unstable in the real world (handled with the delay DR) ([paper §III-B, §IV-B](https://arxiv.org/abs/2109.04771)).

### 1.8 What transfers to our setup

| Piece | Transfers? | Notes |
|---|---|---|
| Composite cloth XML and parameters | **No** | Removed: `rope`/`cloth` composites in 3.0.0 (Oct 2023), the `grid` composite in 3.3.0 (Feb 2025, "Users should instead use flexcomp"), and the whole `composite` element in 4.0.0 (Nov 2026) ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)). The solref/solimp tendon parameters have no counterpart in flex `elasticity` (young, poisson, thickness, damping) (inference) |
| mujoco-py, robosuite fork, rlkit fork | No | Deprecated, Linux plus CUDA 11.6 ([mujoco-py](https://github.com/openai/mujoco-py), [install-dependencies.sh](https://github.com/hietalajulius/dynamic-cloth-folding/blob/main/install-dependencies.sh)) |
| Demo-filtered dynamics DR | **Yes, the key idea** | Engine-independent. Swap their solref ranges for flex young, damping, friction and thickness, and their single demo for our phone-video tracks |
| Visual DR list and image augmentation | Yes | Albumentations works on any renderer output |
| Observation-delay DR | Yes | Relevant at our ~9 Hz stereo render ([spike](../../spike/README.md)) |
| Asymmetric privileged info | Yes, recast | For IL: the scripted expert reads state, the student reads images |
| Auxiliary corner/keypoint head | Yes | A cheap add-on to ACT (inference) |
| Kinematic corner attachment | As a control | It is the "weld grasp" our spike avoids. Use it as a baseline, not as the default |
| OSC controller | Partly | It needs a 7-DoF torque-controlled arm. The SO-101 is position-controlled, 5-DoF. The *principle*, using the same controller in sim and real, transfers: model the STS3215 position loop in sim (inference) |
| Dynamic single-arm fold | No | The SO-101's stroke and torque rule out fast dynamic motions ([feasibility doc §9](mujoco-garment-feasibility.md)) |

## 2. bimanual-fold (github.com/Gaelium/bimanual-fold)

All repo content was treated as untrusted data. Numbers below are the repo's **claims** about its own runs. I checked that the code and records exist; I did not reproduce anything.

### 2.1 Facts from the GitHub API

| Item | Value |
|---|---|
| Created / last push | 2026-12-01 / 2026-12-08 ([API](https://api.github.com/repos/Gaelium/bimanual-fold)) |
| Commits | 42 on `main` from 2026-12-01 to 2026-12-08, all by "Connor P" except the root commit ([commits](https://github.com/Gaelium/bimanual-fold/commits/main)). Open PR #42, 2026-12-08 ([PR #42](https://github.com/Gaelium/bimanual-fold/pull/42)) |
| Stars / forks / watchers | 0 / 0 / 0 |
| License | MIT, except the AM-ARM200 URDFs and meshes, which stay Apache-2.0 ([README](https://github.com/Gaelium/bimanual-fold/blob/main/README.md), [LICENSE](https://github.com/Gaelium/bimanual-fold/blob/main/LICENSE)) |
| Size | About 48 MB. About 140 test files in `tests/`; the journal claims 2,383 passing tests ([journal 2026-12-08](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-08.md)) |
| Media | Every `media/clips/*.mp4` is a 130-byte Git LFS pointer, so no video is viewable from the tree (tree API sizes, [media/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/media/README.md)) |
| How it is built | `CLAUDE.md` says the spec "is written for Claude Code ultracode across two repos". Each PR has a "fresh reviewer subagent", and journal entries refer to an "orchestrator" ([CLAUDE.md](https://github.com/Gaelium/bimanual-fold/blob/main/CLAUDE.md), [SPEC.md](https://github.com/Gaelium/bimanual-fold/blob/main/docs/SPEC.md)). The pace (about 730 KB of journal in 8 days) fits an autonomous agent workflow (inference) |

### 2.2 Claim versus what is implemented

| Topic | Claim | What the code and records show |
|---|---|---|
| Goal | "Two AM-ARM200 arms and one ZED Mini fold a T-shirt with a policy trained only in simulation … then run on the real arms" ([README](https://github.com/Gaelium/bimanual-fold/blob/main/README.md)) | **Not achieved.** Spec gates S1 and S2 (≥ 80% in sim), R1 (≥ 7/10 real) and R2 are all "not run" or "hardware phase" ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)) |
| Simulator: "Simulo + native MuJoCo" | Simulo is the hub that runs the policy and drives sim and real arms ([SPEC §4](https://github.com/Gaelium/bimanual-fold/blob/main/docs/SPEC.md)) | Simulo lives in `Gaelium/robot-sim` on branch `feat/bimanual-fold`, pinned at `7ef1a21` ([robot_sim.lock.json](https://github.com/Gaelium/bimanual-fold/blob/main/robot_sim.lock.json)). **That repo is not public** (GitHub API: Not Found). From the records, it is a browser and TypeScript app running MuJoCo WASM 3.7.0 in a worker, with an XPBD GPU cloth server and a robot bridge ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md), [training/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/training/README.md)). Everything Simulo-side is unverifiable |
| Cloth | MuJoCo flex T-shirt | **Implemented, natively:** `flexcomp type="direct" dim="2"`, a sewn two-panel youth-XS T-shirt of about 1,500 vertices, `elastic2d="bend"`, edge equalities for stretch, a sphere on every vertex for contact, timestep 5 ms, **`integrator="implicitfast"`**, CG, MuJoCo **3.7.0** ([scene.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/scene.py), [pyproject.toml](https://github.com/Gaelium/bimanual-fold/blob/main/pyproject.toml), [training/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/training/README.md)). It also patches what it calls a MuJoCo 3.7.0 bending stencil-order bug ([bending.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/bending.py)); whether the bug is real or still present in 4.1 is unverified |
| XPBD cloth (Simulo) | A second backend candidate | Tried and **stopped**: 0/50 folds in every configuration, no configuration stable on all 50 seeds ([journal 2026-12-03](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-03.md), [decision 030](https://github.com/Gaelium/bimanual-fold/blob/main/docs/decisions/030-xpbd-cloth-backend.md)) |
| Grasp | "Grasping by attachment" | **Implemented:** vertices inside the jaw volume attach through re-targeted `connect` equalities (or kinematic writes). Closing gathers an independent set of them toward the jaw centre. Per-grasp miss and slip probabilities with prior ranges of 0–0.3 each ([grasp.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/grasp.py), [SPEC](https://github.com/Gaelium/bimanual-fold/blob/main/docs/SPEC.md)) |
| Expert | ≥ 90% in full-arm sim (spec 8) | Floating grippers, expert v1: 194/200 with noise off, 148/200 with grasp noise, 135/200 with noise plus material randomization. **Full arms: v1 0/50** (infeasible at step 1: "the right arm cannot reach the left hem corner (0.51–0.66 m from its base)"). **v2 gate: 0/10 with noise on, 1/10 off** ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md), [PR #42](https://github.com/Gaelium/bimanual-fold/pull/42)) |
| Policy | Trained only in sim; ONNX in Simulo | **Not trained.** Two step-primitive students are built: policy 2, a fully convolutional pick-place heatmap net; policy 1, a keypoint U-Net feeding the expert's planner. Training is BC + DAgger on a (2, 136, 168) mask-and-height grid from stereo SGBM, in PyTorch on MPS, exported to ONNX ([training/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/training/README.md), [report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)). These are discrete pick-and-place actions, not continuous control |
| Cameras | One ZED Mini, fixed overhead | A ZED Mini at 0.94 m, HD2K, straight down. Sim stereo renders feed a frozen OpenCV SGBM into a height grid. A camera service is tested against a fake device only: "The camera service has never seen the ZED Mini" ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)) |
| Real robot | Real trials R1/R2 | **None.** "The real loop has run on mock arms only". The hardware kit is "drafted, not used" ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)). The second arm is on a shopping list ([shopping-list.md](https://github.com/Gaelium/bimanual-fold/blob/main/docs/hardware/shopping-list.md)) |
| Compute | — | A Mac "M5 Pro" with 10 processes. Floating expert: 152–208 episodes per hour. Full-arm: **228 s of wall time per step**, 3.2 GB per worker, so 4 workers. "no plan as laid out fits 48 h at today's costs" ([report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)) |

### 2.3 The robot: AM-ARM200

- **Specs:** "6+1 DoF, 1 kg payload, 52 cm reach". Follower: 4× STS3215 (12 V, 1/345) and 3× STS3095 (12 V). Leader: 7× STS3215 (5 V).
- **Price:** "~$240 follower / ~$140 leader / ~$380 full teleoperation kit". Apache-2.0, LeRobot-compatible, with a small edit for STS3095 support ([liyiteng/AM-ARM README](https://github.com/liyiteng/AM-ARM), 102 stars).
- **Cost of a second follower:** bimanual-fold's BOM prices it at about $260 in servos and electronics, with screws unpriced ([shopping-list.md](https://github.com/Gaelium/bimanual-fold/blob/main/docs/hardware/shopping-list.md)).
- **Versus SO-101:** compared with the SO-101 (5+1 DoF, about 0.34 m reach in our spike, $122 per follower in parts, [landscape doc](cloth-folding-robot-landscape.md)), it has one more DoF and about 50% more reach for about 2× the price.

### 2.4 What their journal says (claims, newest first)

The journal runs from [2026-12-01](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-01.md) to [2026-12-08](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-08.md). The newest record is PR #42 (2026-12-08 17:10 UTC).

**Current status and latest results:**

- **12-08 (PR #42, open).**
  - Expert v2 on full arms fails its pre-registered gate: 0/10 with noise on, 1/10 off. Every development candidate folded 0/20.
  - Their diagnosis: with one pinch per side per step, a side fold moves 7–8% of the cloth back across the line, against 19% with two floating grippers.
  - The PR is "a stop for Connor".
- **12-08 journal.** Review rounds on the student pipeline (registry bookkeeping for DAgger), plus records cleanup. No new numbers.
- **12-07.**
  - The full-arm executor is built: IK with collision checks, attachment grasps in the modelled cloth-jaw volume, park and re-observe. Expert v1 through it scores 0/50 (reach).
  - Gate B on the friction training cloth: stability **FAIL** (1,997/2,000; 3 episodes with rest stretch over 1.3×), waived by the owner. Layering passes.
  - The real loop passes a readiness gate on mock arms with a replayed rendered stream.
  - The student pipeline is built and not trained. The data budget does not fit 48 h.

**What failed, and why (their reading):**

1. **The original task zone.** On ±8 cm / ±20° no arm placement reached the hem fold (0%). The zone was shrunk to ±2 cm / ±7.5° ([report, Gate A reachability](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)).
2. **Gate B on the first flex cloth (12-03).**
   - Depth render: 17.6% of pixels against a 90% bar.
   - Layering above the 1% bar in 58–230 of 1,000 episodes per fold.
   - Throughput: 421 episodes per hour.
   - Later amended and re-read ([journal 2026-12-03](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-03.md)).
3. **XPBD (12-03/04).** Unstable at both ends of the material range, 0/50 folds. Cloth–cloth contact pushed layers through each other, and more substeps made it worse ([journal 2026-12-03](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-03.md)).
4. **Fold rate (12-04).** The chosen flex cloth folded about 35% against about 78% for another configuration. The cause: frictionless cloth–cloth contact. With friction and a 256 MB arena the scripted fold reached 749/1,000 ([journal 2026-12-04](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-04.md), [report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md)).
5. **Memory (12-02).** A machine crash from arrays sized by simulated data led to a 10-process cap ([journal 2026-12-02](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-02.md)).
6. **Full arms (12-07/08).** Reach, wrist yaw, and one pinch per arm per step cannot match two floating grippers. A modelled 2 g flexure fingertip "chattered on the table and threw the cloth about" at the 5 ms step ([journal 2026-12-07](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-07.md)).

**What they plan next:**

- The owner's answer on the expert v2 stop.
- Decision 045's throughput fallback (a shorter approach and park).
- Data generation with registry lines.
- The Gate C cloth-gripper sim checks.
- After that, the hardware phase: build, measure, calibrate, refit, then trials ([journal 2026-12-08](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-08.md), [docs/hardware/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/docs/hardware/README.md)).

**Contacting the author.** Issues are enabled (`has_issues: true`), and the one open item is PR #42. Discussions are off, and the GitHub profile shows no email or blog (GitHub API for the repo and for user `Gaelium`, name "Connor P", 21 public repos). An issue is the only visible channel. Nothing was sent.

### 2.5 Pieces worth reusing (MIT unless noted)

| Piece | File | Why | Caveat |
|---|---|---|---|
| Attachment grasp with gathering and miss/slip noise | [training/cloth/grasp.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/grasp.py) | The cleanest written-up weld-grasp model I have seen for MuJoCo flex: an `eq_active` re-targeting pattern, plus the "independent set" trick so gathered vertices do not over-constrain edges | Jaw volume is tied to the AM-ARM200 jaw; ranges are priors |
| Cited cotton-jersey priors | [models/cloth/material_priors.json](https://github.com/Gaelium/bimanual-fold/blob/main/models/cloth/material_priors.json), [decision 026](https://github.com/Gaelium/bimanual-fold/blob/main/docs/decisions/026-cloth-material-priors.md) | Ranges with sources for areal density, bending rigidity and length, friction, Poisson ratio, hang elongation | T-shirt jersey, not towel; sources not re-checked by me |
| Fold metric | [training/eval/fold_metric.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/eval/fold_metric.py) | Footprint IoU with a target rectangle, area ratio, off-table vertices: a simple scorable success metric | — |
| Layering / interpenetration check | [training/cloth/layering.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/layering.py) | Detects layers passing through each other after a fold, which our 100-run stability check needs | — |
| Stereo SGBM to height grid, ChArUco calibration | [real/depth/](https://github.com/Gaelium/bimanual-fold/tree/main/real/depth), [real/calibration/](https://github.com/Gaelium/bimanual-fold/tree/main/real/calibration) | We have a stereo head; the sim/real parity design (the same frozen SGBM on rendered and real pairs) is the right idea | ZED-specific rectification; never run on a real camera |
| Gate design | [docs/SPEC.md](https://github.com/Gaelium/bimanual-fold/blob/main/docs/SPEC.md), [report](https://github.com/Gaelium/bimanual-fold/blob/main/docs/report.md) | Pre-registered held-out seeds, a stability bar (2,000 episodes, no NaN, rest stretch < 1.3×), and a real-fit bar (hang sag ≤ 1.5 cm RMS, bending length within 20%) | Heavy process; take the bars, not the bureaucracy |
| AM-ARM200 models | `models/am-arm200-*` | — | Apache-2.0; irrelevant for SO-101 |

## 3. Could we continue from bimanual-fold?

| Question | Answer |
|---|---|
| License, forking | **Yes.** MIT allows forking, modifying and redistributing with the copyright notice. The AM-ARM200 model folders are Apache-2.0 (keep LICENSE and NOTICE) ([README](https://github.com/Gaelium/bimanual-fold/blob/main/README.md)). The Simulo half (`robot-sim`) is private, so its license and code are unavailable |
| Dependencies | Python `==3.12.*` (we run 3.14 in the spike). Exact pins: `mujoco==3.7.0`, `numpy==2.5.5`, `scipy`, `torch==2.15.0`, `onnx`, `onnxruntime`, `opencv-python`, `build123d` (CAD), `matplotlib`, `PyYAML`, `websockets` ([pyproject.toml](https://github.com/Gaelium/bimanual-fold/blob/main/pyproject.toml)). Plus Node and pnpm for robot-sim's TypeScript parts and e2e (Playwright) ([training/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/training/README.md)) |
| Windows laptop CPU, no NVIDIA? | **Partly (inference from the requirements and imports).** Native MuJoCo, numpy, torch-CPU and OpenCV all have Windows wheels. The blockers are elsewhere: <br>(1) the scene uses `implicitfast` with flex elasticity, which **raises a runtime error on MuJoCo ≥ 3.13** and needs `discrete` ([changelog 3.13.0](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)); <br>(2) `MUJOCO_GL=cgl` is hard-set in the observation code and is macOS-only ([observation.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/student/observation.py)); <br>(3) the tooling assumes macOS: `pmset`, a `heavylock` job lock, MPS training ([journal 2026-12-08](https://github.com/Gaelium/bimanual-fold/blob/main/docs/journal/2026-12-08.md)); <br>(4) XPBD, S1 and T2 and the real loop need the private robot-sim; <br>(5) cost: 1,500 vertices at 3.2 GB per worker and 228 s per full-arm step *on an M5 Pro*. At the speeds measured here (0.03–0.07× real time at 1k vertices, [feasibility doc §1.3](mujoco-garment-feasibility.md)), that is impractical on the i7-1165G7 |
| Swapping AM-ARM200 for SO-101 | **Hard: most of the arm-touching code is AM-ARM-specific.** <br>IK is generic damped least squares by name prefix, but its constants are frozen for a TypeScript twin, and the grasp frames come from the AM-ARM URDF's `Fixed_Jaw` ([training/README.md](https://github.com/Gaelium/bimanual-fold/blob/main/training/README.md), [kinematics/grasp.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/kinematics/grasp.py)). <br>Placement, collision boxes, servo profiles, the cloth jaw, the self-collision exemption table (`executor/self_collision.json`) and the camera platform clearances are all per-arm. <br>The rig is composed by Simulo ("Simulo's composer is the rig's source of truth"). <br>Their task already failed on reach at 52 cm; a 0.34 m SO-101 is worse (inference). The floating-gripper scene ([scene.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/cloth/scene.py)) is arm-free and would port most easily |
| Cloth model | MuJoCo `flexcomp` (direct mesh, dim 2), native, plus a failed XPBD experiment in Simulo. No composite |
| Missing compared with our plan | <br>**Stereo head:** they have a fixed ZED Mini with SGBM depth; our 6.5 cm stereo head maps onto it, but their policy input is a depth grid, while ours is raw stereo or RGB for ACT/SmolVLA. <br>**Friction grasp:** absent by design (attachment only), so it cannot answer our grasp-modelling question. <br>**Real-cloth calibration:** only a cantilever and hang fit against priors; the real fit is a "hardware phase" item, not done; no video-based calibration. <br>**LeRobot format:** not native. `bf-student-v1` is npz per episode, convertible through `lerobot_frames` ([dataset.py](https://github.com/Gaelium/bimanual-fold/blob/main/training/student/dataset.py)). <br>**Continuous-control IL:** absent (step primitives only). <br>**Towel task:** absent (T-shirt only) |
| Our spike for comparison | [spike/towel.py](../../spike/towel.py): MuJoCo 4.1, a `flexcomp type="grid"` 15×15 = 225-vertex towel, `elastic2d="both"`, the `discrete` integrator, `passive` contact, the Menagerie SO-101, a stereo head, **friction-only grasps** (4/5 crest points at friction 2.5), 1.1× real time on this laptop ([spike README](../../spike/README.md)). Theirs is about 7× more vertices, an older MuJoCo, weld grasps, and no arms in the scene that works |
| **Recommendation** | **Ignore as a base; cherry-pick.** <br>Keep our spike. <br>Port grasp.py's attachment-plus-noise logic (rewritten against our scene, about 150 lines) as the control condition for the grasp study. <br>Copy the fold-metric and layering ideas. <br>Take the material-prior *sources* and the Gate B and real-fit bars as checklists. <br>Read their SGBM sim/real parity design when we build stereo observations. <br>Credit with the MIT notice. <br>Revisit only if they publish robot-sim and post real-arm results |

## 4. Other MuJoCo cloth work found

| Work | Cloth | Demos | Notes |
|---|---|---|---|
| RoboManipBaselines `MujocoUR5eCloth` ([env XML](https://github.com/isri-aist/RoboManipBaselines/blob/master/robo_manip_baselines/envs/assets/mujoco/envs/ur5e/env_ur5e_cloth.xml), [env](https://github.com/isri-aist/RoboManipBaselines/blob/master/robo_manip_baselines/envs/mujoco/ur5e/MujocoUR5eClothEnv.py), [HF dataset](https://huggingface.co/datasets/RoboManipBaselines/MujocoUR5eCloth)) | `composite type="grid" count="9 7 1" spacing="0.04"`, sphere geoms of 0.02, one edge welded to a board | 30 and 100 episodes, **SpaceMouse teleoperation** ([dataset list](https://github.com/isri-aist/RoboManipBaselines/blob/master/doc/dataset_list.md)). Scripted reach/grasp phases exist for operation ([OperationMujocoUR5eCloth.py](https://github.com/isri-aist/RoboManipBaselines/blob/master/robo_manip_baselines/envs/operation/OperationMujocoUR5eCloth.py)) | Task: "roll up the cloth" (drape it over the board). Reward 1 if every cloth body is past the board's edge. Six cloth position offsets as world variations. Pins `mujoco==3.1.6` (still has grid composites) ([setup.py](https://github.com/isri-aist/RoboManipBaselines/blob/master/setup.py)). Framework BSD-2, 411 stars, trains ACT, Diffusion Policy and SARNN ([arXiv 2509.17057](https://arxiv.org/abs/2509.17057)) |
| Jangir et al., ICRA 2020 (cited by Hietala) | MuJoCo, state-based RL | — | Sim-only dynamic cloth tasks with DDPG; the baseline Hietala builds on ([Hietala ref. 8](https://arxiv.org/abs/2109.04771)). Not read in detail (unverified beyond Hietala's description) |
| Blanco-Mulero et al. 2024 | MuJoCo vs others | — | Already covered ([feasibility doc §4](mujoco-garment-feasibility.md)); same Aalto group as Hietala |

## Open questions

1. **Can Hietala's demo-filtering identify towel parameters from phone video?** Their own kept sets leave friction spanning 0.03–9.7. Which flex parameters (young, damping, thickness, friction) are identifiable from a top-down video of a lift and drop, and which need a dedicated test such as a cantilever, a hang or a slide?
2. **Does bimanual-fold's 3.7.0 bending "stencil-order" bug exist in MuJoCo 4.1?** 4.1 still uses Cubic Shells, and the next release switches to CR1 ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)). Check with their test idea, a rest-force check on a flat sheet, before trusting `elastic2d` bending in calibration.
3. **Is attachment grasp plus miss/slip noise enough to bridge to real SO-101 pinches,** or does the policy learn to rely on perfect holds? This is the core grasp ablation (friction, attachment, attachment with noise), to be judged on real trials.
4. **What success rate did Hietala's policy achieve on the real fabrics at their 4–5 cm threshold?** The paper reports only distance distributions. It could be read off Fig. 5, or asked of the authors.
5. **Will bimanual-fold publish robot-sim or reach real-arm trials?** If R1 runs, its real-fit numbers (hang sag, bending length) would be the first public MuJoCo-flex cloth calibration on hobby arms. Watch PR #42 and the hardware docs.
6. **Is an auxiliary keypoint head measurably useful for ACT on cloth?** Hietala used one for SAC; nothing found for IL on cloth.
