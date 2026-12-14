# Porting GarmentLab to MuJoCo: is cheap, realistic garment sim feasible? (as of 2026-12-12)

Scope: we are judging one idea: "port what GarmentLab (an Isaac Sim garment benchmark) does into MuJoCo, so we can run realistic garment simulation on a cheap setup". The setup is SO-101 arms, a laptop with an i7-1165G7 CPU, Intel Iris Xe graphics, no NVIDIA GPU and 16 GB RAM, plus Google Colab through the AI Pro plan. Every claim links to a primary source. "Unverified" means I could not confirm it from a primary source. "Inference" marks my own conclusion. "Measured" marks numbers I measured myself on this laptop with MuJoCo 4.1.0 from PyPI. The scripts are described in the [appendix](#appendix-how-the-measurements-were-made).

Companion doc: [cloth-folding-robot-landscape.md](cloth-folding-robot-landscape.md).

## TL;DR

- **MuJoCo can represent a garment, not just a flat sheet.** A 2D `flexcomp` loads triangles from a mesh file (`type="mesh"`), and `box`/`cylinder`/`ellipsoid` types build closed shells ([XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html)). DeepMind ships a poncho draped on a mannequin, and a drawstring bag in a bin built in its sewn shape ([poncho.xml](https://github.com/google-deepmind/mujoco/blob/main/model/flex/poncho.xml), [PR #3480](https://github.com/google-deepmind/mujoco/pull/3480)). The physics is a real shell model: membrane stretch plus Crouzeix-Raviart bending through `elastic2d`, self-collision, and since 3.14.0 (Sep 2026) an experimental penetration-free IPC contact mode ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)).
- **It is too slow on this laptop at garment resolution (measured).** On this i7-1165G7, DeepMind's own 484-vertex poncho runs at **0.15× real time**. A 1,024-vertex cloth runs at **0.03–0.07×** and a 2,500-vertex cloth at **0.01–0.04×**, single-threaded. So one 60 s fold episode at 2.5k vertices costs roughly **25–100 min** of wall time. RGBench reports its GPU simulator as "approximately 65.0× faster than MuJoCo at 20k vertices", and says "MuJoCo fails entirely at the 40k vertex level" ([arXiv 2511.06434](https://arxiv.org/html/2511.06434)).
- **Grasping thin cloth with a parallel gripper is the known weak spot.** Two 2024 GitHub issues report cloth slipping out of a Franka gripper while a rigid box held fine ([#1480](https://github.com/google-deepmind/mujoco/issues/1480), [#1556](https://github.com/google-deepmind/mujoco/issues/1556), closed as a duplicate). I scripted the stock `pinch.xml` pinch-and-lift example the way its comment describes, at 5 grip settings. **Neither cloth left the table** (measured; my control timing may be at fault, so treat this as a warning, not a verdict). **GarmentLab sidesteps the same problem: its "grasp" welds the cloth to the gripper with a PhysX attachment** instead of using friction ([Control.py](https://github.com/GarmentLab/GarmentLab/blob/main/Env/env/Control.py)).
- **GPU (Colab) is not a rescue yet.** MJX-JAX does not support flex ([MJX docs](https://mujoco.readthedocs.io/en/latest/mjx.html)). MuJoCo Warp calls flex "experimental — not all features are implemented or optimized yet" ([README](https://github.com/google-deepmind/mujoco_warp)). Its parity tracker still lists flex-flex and self-collision as planned or WIP, and `passive` contact and `flexvert` equality as "won't implement" ([#1362](https://github.com/google-deepmind/mujoco_warp/issues/1362)). Self-collision broadphase landed on 2026-11-25 ([PR #1919](https://github.com/google-deepmind/mujoco_warp/pull/1919)), so the tracker lags behind the code.
- **GarmentLab's physics cannot be "ported"; it is a dead PhysX feature.** Garments are PhysX **particle cloth**, a PBD mass-spring model, created with `ClothPrim` and stretch/bend/shear stiffness ([Garment.py](https://github.com/GarmentLab/GarmentLab/blob/main/Env/Garment/Garment.py)). FEM is used only for small elastic items such as gloves and socks ([paper](https://arxiv.org/html/2411.01200v3)). NVIDIA says particle cloth "and the related schemas have been removed" ([Omni Physics migration guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_migration.html)), and GarmentLab is pinned to Isaac Sim 4.0.0 ([README](https://github.com/GarmentLab/GarmentLab)). Any MuJoCo port would need its stiffness values re-tuned from scratch, because the two models do not map onto each other (inference).
- **Licensing blocks redistribution.** The GarmentLab repo has **no license file** (GitHub API reports `license: null`), so the code is all-rights-reserved by default (inference). Its garments come from ClothesNet, Cloth3D and others through a Google Drive link ([README](https://github.com/GarmentLab/GarmentLab)). ClothesNet's license: unverified.
- **Prior art: nobody has published a MuJoCo garment-folding benchmark that I could find.** MuJoCo shows up as a *baseline* that loses ([RGBench](https://arxiv.org/html/2511.06434)). Recent folding benchmarks use Newton ([FabricBench, arXiv 2611.31577](https://arxiv.org/abs/2611.31577)) or Style3D ([FoldNet++, arXiv 2609.12433](https://arxiv.org/html/2609.12433)).
- **Sim-only T-shirt folding can transfer, but at industrial scale.** FoldNet++ claims ">90%" real success from synthetic data only. Generating it took "7 days on a cluster of 96 NVIDIA 4090 GPUs" ([arXiv 2609.12433](https://arxiv.org/html/2609.12433)).

- **Perception and hardware (§7–9).**
  - SpeedFolding (93%, 4,300 real actions, no sim) and FlingBot (sim plus 257 real steps) both used overhead *active* depth sensors: a Photoneo PhoXi and RealSense D415s. In both, pinch-grasp failures were the main failure mode ([2208.10552](https://arxiv.org/pdf/2208.10552), [2105.03655](https://arxiv.org/pdf/2105.03655)).
  - Learned folding policies (ACT, π0) use multi-view RGB with no depth. StereoPolicy beats RGB-D using raw stereo pairs, though on rigid tasks only ([arXiv 2605.09989](https://arxiv.org/html/2605.09989)).
  - SO-101 STS3215 servos reach about 0.19–0.25 s/60° no-load, but the arm's reach of about 0.35 m rules out FlingBot's 0.7 m, 1.4 m/s fling (inference).

**Verdict on "port GarmentLab to MuJoCo":**

- **Worth porting (engine-independent):**
  - Task *definitions*: fold, fling, hang and store sequences, as in the scripted waypoints in [FoldDemo.py](https://github.com/GarmentLab/GarmentLab/blob/main/demo/FoldDemo.py).
  - The idea of keypoint-based scripted demos.
  - Garment meshes, after decimation to about 500–1,500 vertices and manifold repair. RGBench found non-manifold garment meshes "fail to load" in the MuJoCo flex body ([RGBench repo](https://github.com/PeterZs/RGBench)). Check the licenses first.
  - The sim-to-real *vision* tricks: depth noise, point-cloud alignment and keypoint embedding ([paper](https://arxiv.org/html/2411.01200v3)).
- **Not worth porting:**
  - The PhysX particle-cloth parameters.
  - The Isaac/USD scene and robot plumbing.
  - The Leap Motion plus Shadow Hand/UR10e teleop ([Teleoperation/](https://github.com/GarmentLab/GarmentLab/tree/main/Teleoperation)). LeRobot leader arms already cover teleop.
  - The fluid, avatar and inflatable tasks.
- **Biggest risks:**
  1. **Speed.** Below 0.1× real time at useful resolution on this CPU, which kills RL and large demo generation.
  2. **Gripper-cloth contact.** Realistic friction pinching is unproven in MuJoCo. Faking it with a weld equality is what GarmentLab effectively does, but then sim says nothing about real grasp success.
  3. **No validated fidelity for garments.** The only MuJoCo cloth sim-to-real benchmark tested three non-stiff square cloths and found that no simulator "was able to precisely match" the dynamic task ([arXiv 2310.09543](https://arxiv.org/html/2310.09543)).
  4. **A moving target.** The 2D bending model was replaced in the unreleased next version, and "existing 2D flex models will change behavior" ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)).
- **Better use of the effort (inference):**
  - Use a *small* MuJoCo towel or T-shirt scene, under 1k vertices with weld-grasp, as a pipeline and kinematics testbed.
  - If you need sim data at garment fidelity, run Newton (VBD/Style3D) or Genesis on a Colab NVIDIA GPU.
  - Spend the real effort on real SO-101 teleop demos, as the companion doc recommends.

## 1. MuJoCo flex for garments

### 1.1 Capabilities

| Question | Answer | Source |
|---|---|---|
| Closed 3D garment surface (T-shirt with sleeves, tube)? | **Yes, as a 2D flex (triangle shell) in 3D space.** `type="mesh"` "loads the flexcomp points and elements (i.e. triangles) from a mesh file". `cylinder`/`ellipsoid`/`box` build closed surface shells. GMSH element types 2 and 4 map to 2D and 3D flexes | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html) |
| Shipped garment-like examples | `poncho.xml` (a cloth with a neck hole draped on a static mannequin, bending-only), `bag.xml`/`bag_hoop.xml`, `drape.xml` (three cloths on a sphere), `pinch.xml` (two-finger pinch-and-lift), `cloth_sdf.xml`, `flag.xml` | [model/flex](https://github.com/google-deepmind/mujoco/tree/main/model/flex) |
| Rest shape | The bag example's "rest state is the built state, so it starts stress-free", so sewn 3D shapes are fine as rest shapes | [PR #3480](https://github.com/google-deepmind/mujoco/pull/3480) |
| Non-manifold meshes | RGBench: two garments with "non-manifold meshes (self-intersecting / non-watertight)" "fail to load" in "PyBullet, Isaac Sim, and the MuJoCo flex body" | [RGBench repo](https://github.com/PeterZs/RGBench) |
| Stretch/shear model | `elastic2d` = `none`/`bend`/`stretch`/`both`, with `young`, `poisson`, `thickness`, Rayleigh `damping`. Continuum StVK model, "equivalent to piecewise linear finite elements". Alternative: edge equality constraints (a "lumped" model) or `flexvert` equality for coarse cloth meshes (Chen, Kry and Vouga 2019) | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html), [modeling](https://mujoco.readthedocs.io/en/latest/modeling.html), [changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst) |
| Bending model | 4.1.0 used Cubic Shells. The unreleased next version switches to area-weighted Crouzeix-Raviart (CR1), because Cubic Shells was "up to 2.8x stiffer along one diagonal" and "ignored Poisson coupling". An open issue (#3960, 2026-11-25) reports that 4.0.1 twist energy is 1.3–2.4× too stiff | [changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst), [#3960](https://github.com/google-deepmind/mujoco/issues/3960) |
| Old elasticity plugins | `mujoco.elasticity.shell` / `membrane` plugins were used in 2024 issues ([#1480](https://github.com/google-deepmind/mujoco/issues/1480), [#1556](https://github.com/google-deepmind/mujoco/issues/1556)). Today, elasticity is built into `flex/elasticity` | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html) |
| Self-collision | `selfcollide` = `none`/`narrow`/`bvh`/`sap`/`auto` (auto = SAP in 1D/2D). "Pruning of collision pairs is essential". "Set selfcollide="none" unless the flex folds onto itself" (folding does exactly that) | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html), [modeling](https://mujoco.readthedocs.io/en/latest/modeling.html) |
| Penetration-free contact | `<flag ipc="enable"/>` (3.14.0, Sep 2026): "experimental", supported for dim-2 flexes, "Every committed position update is verified intersection-free by continuous collision detection". **Contacts in that release "are frictionless"**. The upcoming version adds "lagged Coulomb friction" for *interpolated* flexes. `mj_getState`/`mj_setState` do not capture full IPC state ("exact replay is not supported") | [changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst) |
| `passive` contact | An experimental penalty contact. "Being a penalty force, it does not guarantee non-penetration" | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html) |
| Integrator limits | Only `discrete` integrates flex elasticity implicitly. Under `implicit`/`implicitfast`, flex elasticity raises a runtime error. PGS and `noslip_iterations` are not supported with flex | [modeling](https://mujoco.readthedocs.io/en/latest/modeling.html) |
| Attachments | "Mocap attachments are not supported for non-rigid flexes with elasticity" | [XML reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html) |

### 1.2 Grasping and pinching thin cloth

- **#1480 (2024), "Grasping cloth object using Franka gripper".** The cloth slips from the fingers even with a larger `radius` and different contact parameters. "In the same environment grasping works well with a rigid object (box)". The commenter is David Blanco-Mulero, first author of the sim-to-real benchmark [2310.09543](https://arxiv.org/html/2310.09543). Status: closed, no fix described in the thread ([#1480](https://github.com/google-deepmind/mujoco/issues/1480)).
- **#1556 (2024).** Panda hand and flex contact failed the same way. It was closed as a duplicate of #1480 ([#1556](https://github.com/google-deepmind/mujoco/issues/1556)).
- **Since then.** DeepMind added `pinch.xml`, which compares standard contact with `passive` contact on a two-finger pinch-and-lift of a 9×9 cloth. Passive contacts now also handle "moving and mocap rigid bodies" (4.1.0) ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)).
- **My test (measured).** I lowered the gripper, closed it with grasp control at 0.16–0.30, and lifted it to 0.30 m. The pads rose to z = 0.338 m while the highest cloth vertex stayed at 0.038–0.039 m, for both contact modes. Inconclusive (it may be my scripting), but nothing suggests friction grasping is solved.
- **Isaac Sim has the same problem.** In a 2025 NVIDIA forum report, particle cloth penetrated the Franka gripper and "slips out", while a rigid cube held. The thread was closed without a fix ([forum](https://forums.developer.nvidia.com/t/isaac-sim-4-5-has-major-issues-with-collisions-between-particle-cloth-and-the-franka-robot/333193)). **GarmentLab avoids it with `PhysxPhysicsAttachment`**, which welds garment particles to a block at the gripper, and collision groups that filter out gripper-garment contact ([Control.py](https://github.com/GarmentLab/GarmentLab/blob/main/Env/env/Control.py)).
- **The weld workaround is standard.** A 2026 paper proposes the same idea as a simulator-agnostic grasp model. Cloth points inside a box volume are "carried with the gripper", "avoiding contact and friction modelling" ([arXiv 2609.29340](https://arxiv.org/abs/2609.29340)).
- **MuJoCo equivalent (inference, untested).** Every flex vertex is a body, so a `weld`/`connect` equality between the gripper and the nearest vertices, toggled with `eq_active`, should reproduce GarmentLab's grasp.

### 1.3 CPU performance on this laptop (measured)

Machine: 11th Gen Intel i7-1165G7 (4 cores, 8 threads), MuJoCo 4.1.0, one `mj_step` thread. Cloth: a 0.5 m square, `elastic2d="both"`, `discrete` integrator, dt = 2 ms, dropped onto a floor and a box so it drapes and folds.

| Scene | Flex vertices | Steps/s | × real time | Notes |
|---|---|---|---|---|
| `pinch.xml` (DeepMind) | 162 (two 9×9 cloths) | 574 | 1.15 | Small cloth |
| `drape.xml` (DeepMind) | 507 (3 cloths) | 97.5 | 0.20 | Passive contact, self-collide |
| `poncho.xml` (DeepMind) | 484 | 30.6 (dt = 5 ms) | 0.15 | Cloth on a mannequin |
| Grid 20×20, contact solver, self-collide off/on | 400 | 55 | 0.11 | ~2,200 contacts |
| Grid 20×20, passive contact | 400 | 94 | 0.19 | |
| Grid 32×32, contact solver (CG) | 1,024 | 17 | 0.03 | ~5,800 contacts |
| Grid 32×32, passive contact (CG / Newton) | 1,024 | 31 / 33 | 0.06–0.07 | |
| Grid 32×32 in free fall, no contact (CG / Newton) | 1,024 | 33 / 47 | 0.07–0.09 | Elasticity solve alone |
| Grid 50×50, contact solver | 2,500 | 5.5–6.2 | 0.01 | ~14,400 contacts |
| Grid 50×50, passive contact | 2,500 | 21 | 0.04 | |

Takeaways (inference): cost grows faster than linearly with vertex count, and even without contact the implicit elasticity solve caps a 1k-vertex cloth below 0.1× real time. Four cores give about 4 parallel environments, so data generation at 1–2.5k vertices is roughly 2–15 sim-seconds per wall-minute. A 4,000-vertex T-shirt would be slower still (not measured). The next MuJoCo release claims 1.5–2.3× speedups on 2D `discrete` CG cloth ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)). That helps, but it does not change the order of magnitude.

Other performance signals:

- RGBench: "approximately 65.0x faster than MuJoCo at 20k vertices", and "MuJoCo fails entirely at the 40k vertex level" ([arXiv 2511.06434](https://arxiv.org/html/2511.06434)).
- MuJoCo's docs: "Large flexes with thousands of bodies are slow, so collision pruning matters" (paraphrase of the [modeling](https://mujoco.readthedocs.io/en/latest/modeling.html) performance notes).
- Interpolated flexes (`dof="trilinear"`) decouple cost from mesh resolution while "collisions still use the full mesh". The docs say to use them "unless the body is a true thin rod or plate, or bends heavily" ([modeling](https://mujoco.readthedocs.io/en/latest/modeling.html)). A folding garment is exactly that case (inference).

### 1.4 Stability and bug reports (GitHub)

| Issue | Date | What |
|---|---|---|
| [#3364](https://github.com/google-deepmind/mujoco/issues/3364) | 2026-06 | "Severe numerical instability (NaN/Inf in QACC) of MuJoCo flexcomp when parent body has non-ide[ntity pose]" |
| [#3535](https://github.com/google-deepmind/mujoco/issues/3535) | 2026-08 | "Out-of-bounds read in sweep-and-prune collision broadphase with more than 32768 items" (fixed). This is the self-collision path for large cloth |
| [#3330](https://github.com/google-deepmind/mujoco/issues/3330) | 2026-06 | A complex rigid flex mesh: "Too many contacts. The arena memory is full", then a crash, and 5–40 fps |
| [#2562](https://github.com/google-deepmind/mujoco/issues/2562) | 2025-04, open | "Unstable Simulation for soft material, if the initial euler was set" |
| [#3960](https://github.com/google-deepmind/mujoco/issues/3960) | 2026-11, open | 2D bending has no Poisson coupling (the fix is in the unreleased version) |
| [#1480](https://github.com/google-deepmind/mujoco/issues/1480), [#1556](https://github.com/google-deepmind/mujoco/issues/1556) | 2024 | Cloth slips from the gripper |

The flex code is under heavy active development: IPC, continuous collision, passive contact and a bending rewrite all landed in 2026 ([changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)). That is good for capability but bad for a stable target. Several releases carry "Breaking API changes" for flex fields.

## 2. MJX / MuJoCo Warp: can cloth run on a Colab GPU?

| Backend | Flex status | Hardware |
|---|---|---|
| MJX-JAX | Flex "Not supported" ([MJX docs](https://mujoco.readthedocs.io/en/latest/mjx.html)) | NVIDIA/AMD GPU, TPU |
| MuJoCo Warp | "Flex: experimental — not all features are implemented or optimized yet". Differentiability "not yet available" ([README](https://github.com/google-deepmind/mujoco_warp)) | "requires an NVIDIA GPU for fast simulation but supports CPU for development and debugging" (same) |

Details from the Warp parity tracker ([#1362](https://github.com/google-deepmind/mujoco_warp/issues/1362), body last edited 2026-10-31):

- **Implemented:** `dof="full"`, SVK elasticity, dim-2 bending, collisions between geoms (sphere, capsule, box, cylinder) and the flex, plane collisions, edge equality, CG and Newton.
- **Planned:** trilinear/quadratic DOFs, mesh-flex collision, flex-flex collision, and implicit bending stiffness ("Bending is computed explicitly").
- **WIP:** self-collision.
- **Won't implement:** `passive` contacts and `mjEQ_FLEXVERT` (used by `poncho.xml`).

Merged PRs have since added `elastic2d` (2026-07-09, [#1481](https://github.com/google-deepmind/mujoco_warp/pull/1481)), BVH flex-flex and self-collision broadphase (2026-11-25, [#1919](https://github.com/google-deepmind/mujoco_warp/pull/1919)) and IPC optimisation (2026-12-09, [#2100](https://github.com/google-deepmind/mujoco_warp/pull/2100)).

**Answer (inference):** a simple 2D cloth with geom contact probably runs on a Colab NVIDIA GPU today through MuJoCo Warp. A folding T-shirt needs self-collision plus a mesh gripper, and that is bleeding edge. The two features that make the CPU version workable for grasping are missing on Warp: `passive` contact (won't implement) and mesh collisions (planned). Whether flex runs on a Colab T4 specifically: unverified.

## 3. GarmentLab: what it contains

| Part | Content | Engine-independent? |
|---|---|---|
| Physics | Isaac Sim 4.0.0 ([README](https://github.com/GarmentLab/GarmentLab)). PBD "for large garments and fluid". FEM "for small elastic garments like gloves and socks, and everyday objects like toys and sponges" ([paper](https://arxiv.org/html/2411.01200v3)). Garments are PhysX `ClothPrim` particle cloth with `stretch_stiffness`, `bend_stiffness`, `shear_stiffness`, `spring_damping` and a particle self-collision flag ([Garment.py](https://github.com/GarmentLab/GarmentLab/blob/main/Env/Garment/Garment.py)) | **No.** Particle cloth is "a PBD mass-spring system" and has been "removed" from current Omni Physics ([migration guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/deformables/deformable_migration.html)) |
| Assets | Garments from ClothesNet in 11 categories, plus 9,000+ objects from ShapeNet, PartNet, YCB and PartNet-Mobility ([paper](https://arxiv.org/html/2411.01200v3)). Also Cloth3D per the README. Shipped as USD files via Google Drive ([README](https://github.com/GarmentLab/GarmentLab)) | **Mostly.** The meshes are reusable after USD→OBJ conversion, decimation and manifold repair (inference) |
| Tasks | 20 tasks in 5 groups: Garment-Garment, Garment-Fluid, Garment-FEMObjects, Garment-Rigid, Garment-Avatar ([paper](https://arxiv.org/html/2411.01200v3)). Demos: Fold, BimanualFold, Fling, Hang, HatHang, Store, Wash, Pile, Human, Tactile ([demo/](https://github.com/GarmentLab/GarmentLab/tree/main/demo)) | **Partly.** Fold is a hard-coded list of grasp/move/ungrasp waypoints for one garment ([FoldDemo.py](https://github.com/GarmentLab/GarmentLab/blob/main/demo/FoldDemo.py)). The waypoints transfer; success checks were not found in `FoldEnv.py` (unverified whether a fold metric exists elsewhere) |
| Grasp | `AttachmentBlock` with `PhysxPhysicsAttachment` and collision filtering ([Control.py](https://github.com/GarmentLab/GarmentLab/blob/main/Env/env/Control.py)) | The concept transfers (a weld equality in MuJoCo) |
| Robots | Franka with parallel gripper, UR5 with suction, Ridgeback-Franka, ShadowHands on UR10e, ActorCore human avatars ([paper](https://arxiv.org/html/2411.01200v3)) | No SO-101. Menagerie already has an SO-101 MJCF ([landscape doc](cloth-folding-robot-landscape.md)) |
| Teleop | Leap Motion hand tracking retargeted to a Shadow Hand and UR10e, in sim and real ([Teleoperation/](https://github.com/GarmentLab/GarmentLab/tree/main/Teleoperation), paper appendix I) | Not useful for SO-101 leader/follower (inference) |
| Sim-to-real | Keypoint embedding alignment (InfoNCE), depth noise injection, and point-cloud affine alignment by Chamfer distance. Real results out of 15 trials: T-shirt fold UGM 10, DIFT 8, Affordance 6. Without point-cloud alignment, UGM drops to 2 ([paper](https://arxiv.org/html/2411.01200v3)) | **Yes.** These are perception-side and engine-independent |
| Learning baselines | PPO fold (`rl_fold`), UniGarmentManip inference ([repo tree](https://github.com/GarmentLab/GarmentLab/tree/main/LearningBaseline)). UGM training took about 22 GB of VRAM and about 12 h on an RTX 3090 ([paper](https://arxiv.org/html/2411.01200v3)) | Policy code yes; env glue no |
| Licenses | Repo: **no license** (GitHub API `license: null`, last push 2025-03-02). Paper: CC BY-NC-SA 4.0 per arXiv ([paper](https://arxiv.org/html/2411.01200v3)). ClothesNet: license unverified ([ClothesNet paper](https://arxiv.org/pdf/2308.09987)). Cloth3D: has its own terms, per the GIM3D notes surfaced in search (unverified) | Do not redistribute code or assets without permission (inference) |

Sibling project: DexGarmentLab (Isaac Sim 4.5, dexterous hands, no license per the GitHub API, last push 2026-03-29) ([repo](https://github.com/wayrise/DexGarmentLab)).

## 4. Prior art: garments in MuJoCo

| Work | What | MuJoCo role |
|---|---|---|
| Blanco-Mulero et al., RA-L 2024 ([arXiv 2310.09543](https://arxiv.org/html/2310.09543)) | Real vs sim for dynamic and quasi-static manipulation of 3 square cloths | MuJoCo had the lowest gap of the 4 engines, but "none… precisely match[ed]". T-shirts were left as future work |
| RGBench, Nov 2025 ([arXiv 2511.06434](https://arxiv.org/html/2511.06434), [repo](https://github.com/PeterZs/RGBench)) | 6,000+ garment meshes (about 2k from ClothesNet), real fling/fold/grasp captures, a new GPU FEM simulator | MuJoCo is a speed baseline and fails at 40k vertices. The repo ships "MuJoCo XMLs" as scaffolding, but the reference wrappers are PyBullet and Isaac. Code MIT, captures CC-BY 4.0, garment library non-commercial. The simulator is not released yet |
| DeepMind examples ([model/flex](https://github.com/google-deepmind/mujoco/tree/main/model/flex)) | Poncho on a mannequin, bag, drape, pinch | Demos, not a benchmark |
| bimanual-fold ([repo](https://github.com/Gaelium/bimanual-fold)) | Claims a sim-only T-shirt folding policy on two AM-ARM200 arms with "Simulo + native MuJoCo" | 0 stars, no results on the landing page. Unverified |
| FabricBench, Nov 2026 ([arXiv 2611.31577](https://arxiv.org/abs/2611.31577)) | 6 bimanual fabric tasks. Best policy 77% average success, but none above 36% on long-horizon T-shirt folding | Not MuJoCo: built on a Newton solver with contact-force grasping. In grasp-hold-release tests it succeeded in 45/45 trials, versus 0 for the baselines |

**Conclusion (inference):** I found no MuJoCo-based garment *benchmark*. The 2025–2026 garment benchmarks moved to GPU FEM/VBD solvers (Newton, Style3D, custom ones) and cite MuJoCo as too slow at garment resolution.

## 5. Alternatives for cheap garment sim

| Option | Cloth model | Runs without an NVIDIA GPU? | Garment / gripper evidence | Notes |
|---|---|---|---|---|
| **MuJoCo flex** (CPU) | StVK membrane + bending shell, IPC (experimental) | **Yes** (measured above) | Poncho/bag demos. Gripper slip issues | Realistic only below ~1k vertices on this laptop |
| **Newton** (NVIDIA, Apache-2.0) | VBD, Style3D (projective dynamics), XPBD, semi-implicit (differentiable). Can couple MuJoCo robots with VBD cloth ([README](https://github.com/newton-physics/newton)) | "NVIDIA GPU (Turing or newer)". "macOS runs on CPU" (same). Also ran on Windows CPU here, at about 0.005× real time (measured, see below) | `cloth_franka` example: Franka with a `unisex_shirt.usd` mesh, VBD with self-contact ([example](https://github.com/newton-physics/newton/blob/main/newton/examples/cloth/example_cloth_franka.py)). FabricBench is built on it | **Best fit for Colab** (a T4 is Turing, inference) |
| **Genesis** (Apache-2.0) | PBD cloth (`gs.materials.PBD.Cloth`), FEM, MPM, IPC via libuipc ([repo](https://github.com/Genesis-Embodied-AI/Genesis)) | **CPU yes, slowly.** Intel GPUs have "no simulation backend, so run the physics on `gs.cpu`". The IPC coupler is NVIDIA-only ([install docs](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html)) | `pbd_cloth.py`, "IPC robot cloth teleop" example. PBD can "attach some particles to a rigid link" (a weld grasp) ([PBD API](https://genesis-world.readthedocs.io/en/latest/api_reference/engine/solvers/pbd_solver.html)) | PBD self-collision is not described in its API docs (unverified) |
| **DiffCloth** (MIT) | Differentiable projective dynamics with dry friction | CPU C++. Tested on Ubuntu 22.04 and macOS 12, no Windows ([repo](https://github.com/omegaiota/DiffCloth)) | T-shirt, hat, sock, dress demos. No robot gripper | Stale: last push 2024-05-10 (GitHub API) |
| **Isaac Sim / GarmentLab** | PhysX particle cloth (removed upstream) / surface deformables | No (RTX-class GPU, see the [landscape doc](cloth-folding-robot-landscape.md)) | GarmentLab demos | Not usable on this laptop or on Colab |
| **PyBullet / SoftGym** | Mass-spring / FleX | PyBullet yes, FleX no | See the [landscape doc](cloth-folding-robot-landscape.md) | Larger reality gap ([2310.09543](https://arxiv.org/html/2310.09543)) |

**Newton on CPU (measured).** Newton 1.9.0 with Warp 1.20.1 installs and runs on Windows without CUDA. Warp warns that "GPU execution will not be available". The `cloth_franka` example (a 6,436-vertex shirt, VBD with self-contact, Featherstone Franka plus IK, 60 fps with 10 substeps) ran with `--device cpu --viewer null --benchmark` at **0.271 FPS**, which is about **0.005× real time** on this laptop. So it is correct on CPU but unusable for data generation. Its home is a Colab GPU (inference).

## 6. Sim-to-real for cloth and garment folding, 2024–2026

| Work | Approach | Quantitative result |
|---|---|---|
| FoldNet++ (CoRL 2026, [arXiv 2609.12433](https://arxiv.org/html/2609.12433)) | 1K T-shirts, 120K synthetic episodes in Style3D FEM, keypoint-scripted demos | Sim-only ">90%" end-to-end unfold-to-fold on unseen real shirts. Ablation: sim-only 9/10. On aggressive starting configurations, real-only got 2/10 vs 9/10 with sim plus grasp-focused real fine-tuning. Generation: 7 days on 96× RTX 4090 |
| GarmentLab ([arXiv 2411.01200](https://arxiv.org/html/2411.01200v3)) | Perception-side sim-to-real (alignment, noise, keypoint embedding) | Real T-shirt fold 10/15 (UGM). Without point-cloud alignment, 2/15 |
| FabricBench ([arXiv 2611.31577](https://arxiv.org/abs/2611.31577)) | Newton-based sim used for evaluation | Zero-shot π0.5 on a real robot keeps the sim task-difficulty order, Spearman ρ = 0.94. No policy above 36% on long-horizon T-shirt folding |
| RGBench ([arXiv 2511.06434](https://arxiv.org/html/2511.06434)) | Measured fabric parameters plus a GPU FEM simulator, compared against real captures | Sim-to-real gap reduced by "over 20% on average", up to 77% for complex garments. Cakeskirt grasp CD 0.0269 vs PyBullet 0.0487 and Isaac 0.0517 |
| Sim-and-Real Co-Training ([arXiv 2503.24361](https://arxiv.org/abs/2503.24361)) | Mixing sim and real demos | +38% real-world performance on average. Cloth tasks: not stated in the abstract |
| PhysTwin ([arXiv 2503.17973](https://arxiv.org/abs/2503.17973)) | Spring-mass digital twin plus Gaussian splats, fitted from sparse videos. Covers cloth | "Outperforms competing methods". No numbers in the abstract |
| Cloth-Splatting (CoRL 2024, [arXiv 2501.01715](https://arxiv.org/abs/2501.01715v1)) | Mesh plus Gaussian splatting for cloth state estimation from RGB | "57% more accurate and 85% faster" than the best baseline |
| DiffCP ([arXiv 2311.05141](https://arxiv.org/pdf/2311.05141)) | Differentiable cloth parameter identification from real video | Garment experiments; numbers not extracted here |
| Simulator-in-the-loop refinement ([arXiv 2606.24552](https://arxiv.org/abs/2606.24552)) | Real-to-sim cloth state from one RGB image, plus MPPI in the FLASH simulator | "Higher success rates than baselines". No numbers in the abstract |
| Blanco-Mulero et al. ([arXiv 2310.09543](https://arxiv.org/html/2310.09543)) | Benchmark of 4 engines including MuJoCo | MuJoCo lowest gap. All engines need per-task parameter tuning |

Pattern (inference): successful sim-only garment folding (FoldNet++) used a commercial-grade FEM cloth engine and hundreds of GPU-days. Cheaper wins came from perception-side alignment (GarmentLab) or from sim used for *evaluation ranking* (FabricBench), not from a hobby simulator.

## 7. SpeedFolding and FlingBot: setups in detail

| | **SpeedFolding** (IROS 2022, [arXiv 2208.10552](https://arxiv.org/pdf/2208.10552)) | **FlingBot** (CoRL 2021, [arXiv 2105.03655](https://arxiv.org/pdf/2105.03655)) |
|---|---|---|
| Robot | One ABB YuMi (dual-arm) with parallel-jaw grippers. Fingertips "extended by small 3D printed teeth". A "thin sponge mattress" on the table so the grippers can reach under the cloth | Two UR5s facing each other, 1.35 m apart. One Schunk WSG50, one OnRobot RG2. A "2-inch rubber mat" workspace and sponge tips on the fingers |
| Cameras | **Structured light, not stereo.** A Photoneo PhoXi gives overhead grayscale and depth, and the network input is 256×192×2 (depth + grayscale). Plus a 1080p GESMATEK RGB webcam overhead, used only for coverage, because the garment often leaves the PhoXi's field of view | **Two Intel RealSense D415 (active IR stereo, RGB-D).** One top-down for the policy, which takes 64×64 RGB crops. One frontal, used to detect when the cloth is stretched (instead of a force sensor) and to detect grasp failures. The authors note the "Azure Kinect v3 has significantly less noisy and more accurate depth images than the Intel Realsense D415", but report numbers only with RealSense |
| Action primitives | Learned: **Fling**, Pick-and-place (the other arm presses down), Drag, plus a "Sufficiently Smoothed" classifier. Heuristic: **Fold** (bimanual pick-and-place) and Move. Plus a combined Fling-to-fold. Every grasp uses a fixed routine: come 4 cm above, tilt 8°, slide 1 cm | One **pick, stretch, fling** primitive. Lift to 0.30 m, stretch taut, fling "forward 0.70m at 1.4m s−1 then pull backwards 0.50m at 1.4m s−1", place. Speed and trajectory are fixed. Baselines: Pick & Place, Pick & Drag |
| Fling stretch sensing | "until a force threshold is reached, measured using the arms' internal force sensors" | Frontal RGB-D cloth mask: pull apart "until the top of the cloth is no longer bent" |
| Data | **4,300 real actions on a single T-shirt.** 600 scenes hand-annotated in 1 h, 2,200 self-supervised actions in 16 h, and 1,500 re-annotated in 3 h. No simulation | **Simulation first** (custom PyFleX, ~150,000 sim steps, "6 days on a machine with a GTX 1080 Ti"), then **257 real experience steps over 150 cloth tasks** for fine-tuning |
| Metric and results | Fold success by majority vote of 3 reviewers, horizon 10 actions, 15 trials each. Known T-shirt: **93%**, 108.7 s, 30.8 folds/h. Fling-to-fold: 93%, 40.9 folds/h. Unseen towel 87%, unseen T-shirt 80%. Grasp success over 96% on known garments | Normalised coverage (cloth mask pixels over the flattened mask). Sim: over 80% coverage within 3 actions. Real: "over 80% on all cloth types". Before fine-tuning, 69.8% on normal cloth. Fine-tuning added 12.1%. Real grasp success 78.0% (tea towel), 45.0% (bath towel), 75.8% (shirt). Fling primitive median 16.7 s |
| Failure mode | Motion-planning errors excluded. FlingBot as a baseline failed to reach 80% coverage on their setup because of "frequent grasp failures" | "Grasping failures… constituted all of our real-world pipeline failure cases" |

**Takeaway (inference):** in both systems the hard part was physical pinch grasping (teeth, sponge, rubber tips), not perception. Both used an active depth sensor (structured light or IR-projector stereo) overhead. SpeedFolding needed no simulation at all.

## 8. Stereo RGB versus depth cameras for cloth

- **Passive stereo needs texture.** Intel's RealSense projector white paper says active stereo adds a projector "that overlays the observed scene with a semi-random texture that facilitates finding correspondences, in particular in the case of texture-less surfaces like indoor dimly lit white walls" ([white paper](https://realsenseai.com/wp-content/uploads/2019/03/WhitePaper_on_Projectors_for_RealSense_D4xx_1.0.pdf)). The D415/D435 are active stereo cameras for that reason (same).
  - Plain, single-colour fabric indoors is that kind of surface, so passive block-matching stereo (for example a ZED in classic mode or a DIY webcam pair) will leave holes and noise on it (inference). I found **no primary source that measures stereo failure on fabric specifically** (unverified).
  - Cloth folds are millimetre-thick layers. GarmentLab injects depth noise in sim precisely because real depth is noisy ([paper](https://arxiv.org/html/2411.01200v3)), and FlingBot found D415 depth noticeably noisier than Kinect ([arXiv 2105.03655](https://arxiv.org/pdf/2105.03655)).
- **Learned stereo and monocular depth exist and are used in manipulation, but not yet for cloth.**
  - FoundationStereo (CVPR 2025): a zero-shot stereo model trained on about 1M synthetic pairs, with a backbone that borrows monocular priors from vision foundation models ([arXiv 2501.09898](https://arxiv.org/abs/2501.09898)). A real-time variant exists, Fast-FoundationStereo ([arXiv 2512.11130](https://arxiv.org/pdf/2512.11130)).
  - Depth Anything V2 is a monocular depth foundation model ([arXiv 2406.09414](https://arxiv.org/abs/2406.09414)). StereoViT initialises a stereo transformer from Depth Anything V2 for grasping and diffusion-policy features ([arXiv 2612.07985](https://arxiv.org/pdf/2612.07985)); details beyond the search snippet are unverified.
  - DepthWorld reports that Depth Anything 3 gave noisy, over-smoothed depth in its setting ([arXiv 2610.08780](https://arxiv.org/pdf/2610.08780); search snippet, unverified).
  - None of these report cloth tasks (unverified, based on abstracts and snippets).
- **Policies on stereo RGB pairs without explicit depth do work, and beat depth input.** StereoPolicy (2026) feeds left and right images straight into the policy with cross-attention, with no depth map ([arXiv 2605.09989](https://arxiv.org/html/2605.09989)). Cameras were ZED Minis (external and wrist, 6.3 cm baseline). Results:

  | Comparison | StereoPolicy-DP | Other |
  |---|---|---|
  | Real tabletop, average over 5 tasks, vs monocular RGB | 59% | 43% |
  | Same, vs RGB-D | 59% | 41% (RGB-D got 0/20 on glass-cup hanging) |
  | ToolHang sim, vs FoundationStereo depth + RGB-D | 94% | 44% |

  Its tasks are rigid (cups, toast, banana). There is no cloth.
- **Multi-view RGB with no depth is already the norm for learned folding.** ALOHA/ACT uses "four Logitech C922x webcams, each streaming 480×640 RGB images" (two wrist, front, top) ([arXiv 2304.13705](https://arxiv.org/abs/2304.13705)). π0 observations are "multiple RGB" images, for example two wrist cameras plus a base camera on bimanual setups, and π0 does laundry folding ([arXiv 2410.24164](https://arxiv.org/html/2410.24164)). OpenVLA-OFT shirt folding on ALOHA uses the same RGB rig ([site](https://openvla-oft.github.io/)).
- **Implication (inference):**
  - For imitation learning on SO-101 (ACT/SmolVLA/π0.5), two or three cheap RGB cameras (wrist plus overhead) are proven enough.
  - Depth, from an active RGB-D sensor or FoundationStereo on a stereo pair, matters mainly for *engineered* pipelines like SpeedFolding/FlingBot, which pick grasp points from a height map, or for sim-to-real with point-cloud observations (GarmentLab).
  - If you buy one depth sensor, an active-IR stereo camera (D4xx-style) avoids the low-texture problem that a passive stereo pair has on plain fabric.

## 9. Can SO-101 servos (STS3215) do a dynamic fling?

The SO-101 follower uses six STS3215 **7.4 V, 1/345 gear (C001)** servos. The leader mixes C001, C044 (1/191) and C046 (1/147) ([SO-ARM100 BOM](https://github.com/TheRobotStudio/SO-ARM100)). The 7.4 V follower servo "has a stall torque of 16.5kg.cm at 6V (and likely slightly less for a 5V power supply)". A 12 V, 30 kg·cm version is the optional upgrade and needs a 12 V 5 A+ supply (same).

| Variant | Source | No-load speed | Stall torque | Rated torque | Stall current |
|---|---|---|---|---|---|
| STS3215 7.4 V (Waveshare ST3215-7.4V) | [Waveshare](https://www.waveshare.com/st3215-servo.htm?sku=33014) | 0.192 s/60° (52 RPM) @ 7.4 V | 19.5 kg·cm @ 7.4 V | not listed | 2.5 A |
| STS3215 12 V (Waveshare ST3215) | same | 0.222 s/60° (45 RPM) @ 12 V | 30 kg·cm @ 12 V | not listed | 2.7 A |
| STS3215 C044, 1/191 (Feetech spec sheet) | [Akizuki/Feetech PDF](https://akizukidenshi.com/goodsaffix/ST-3215-C044%20SEPC.pdf) | 0.137 s/60° (73 RPM) @ 6 V; 0.116 s/60° (86 RPM) @ 7.4 V | 12.5 / 16 kg·cm @ 6 / 7.4 V | 4.1 / 5.2 kg·cm | 3.2 / 3.8 A |
| Follower C001, 1/345 | [SO-ARM100 README](https://github.com/TheRobotStudio/SO-ARM100) | **Not published as a separate sheet** (unverified). Scaling C044 by gear ratio gives about 0.25 s/60° @ 6 V (inference) | 16.5 kg·cm @ 6 V | — | — |

The C044 sheet also lists feedback of "Load, Position, Speed, Input Voltage, Current, Temperature", which could stand in for a force threshold when stretching cloth (inference) ([spec PDF](https://akizukidenshi.com/goodsaffix/ST-3215-C044%20SEPC.pdf)). The Menagerie SO-101 model caps each joint at ±2.94 N·m ([so101.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml)).

**Speed estimate (inference):**

- **Joint speed.** 0.19–0.25 s/60° is about 4.2–5.5 rad/s *no-load*. It will be lower under load, and lower again on the stock 5 V supply.
- **Reach.** The Menagerie model's upper arm is about 0.116 m and its forearm about 0.135 m, plus about 0.1 m from wrist to fingertip, so roughly 0.35 m from the shoulder-lift axis.
- **Tip speed.** Swinging the whole arm from the shoulder gives at most about 1.5–1.9 m/s at the tip with no load. That is in the same range as FlingBot's 1.4 m/s ([arXiv 2105.03655](https://arxiv.org/pdf/2105.03655)).
- **Stroke is the real limit.** FlingBot's fling moves "forward 0.70m… then pull[s] backwards 0.50m". The arms are 1.35 m apart and the cloth is lifted to 0.30 m. An SO-101 with about 0.35 m reach cannot make a 0.7 m straight stroke, and it cannot hold a 0.4–0.7 m wide garment taut between two arms at height while it accelerates (inference).
- **Torque.** 16.5 kg·cm is about 1.6 N·m at stall. At 1.4 m/s, a short arc with a lever arm of about 0.3 m leaves little margin for accelerating the arm's own links (about 0.1 kg each in Menagerie) plus a garment. Expect overshoot or stalls, with the 12 V variant as the mitigation (inference, untested).

**Verdict (inference):** a small-scale, short-stroke "flick" of a towel is plausible. A FlingBot-style fling of a T-shirt is not something the SO-101 is built for. Plan on quasi-static primitives (pick-and-place, drag, fold), like SpeedFolding's non-fling actions.

## Open questions

1. Can MuJoCo flex hold a pinched cloth with friction alone, with `passive` or IPC contact, using the SO-101 gripper geometry? My scripted `pinch.xml` run failed; an interactive run in `simulate` might succeed.
2. How fast is MuJoCo flex at about 800 vertices with `ipc="enable"` and self-collision on a T-shirt mesh? I did not measure IPC.
3. Does MuJoCo Warp flex with `elastic2d` and self-collision run on a Colab T4 or L4, and at what batch throughput?
4. What are the ClothesNet and Cloth3D licenses, and would the GarmentLab authors grant permission to reuse their USD garments?
5. Does GarmentLab have any automatic fold-success metric, or is evaluation visual or manual?
6. Does Genesis PBD cloth do particle self-collision, and how fast is `gs.cpu` at 1–2k particles on this laptop?
7. Will the CR1 bending change in the next MuJoCo release improve garment realism measurably? Issue [#3960](https://github.com/google-deepmind/mujoco/issues/3960) suggests twist energy was off by 1.3–2.4×.
8. What are the real no-load speed and loaded torque of the follower's C001 (1/345) servo at the stock 5 V supply? Feetech publishes a C044 sheet but I found no C001 sheet. Measure joint speed with LeRobot's servo feedback.
9. How well do passive stereo (or FoundationStereo on a cheap stereo pair) and a RealSense-class active sensor do on plain-colour towels and T-shirts at 0.5–1 m? No fabric-specific measurement was found.

## Appendix: how the measurements were made

- **Environment.** MuJoCo 4.1.0 from PyPI in a scratch venv, Python 3.14, Windows 11, i7-1165G7. Timing used single-threaded `mj_step` loops measured with `time.perf_counter`.
- **Grid cloth.** `flexcomp type="grid" dim="2"`, 0.5 m side, `radius=.002`, `mass=.2`, `elasticity young=5e4 poisson=0.3 thickness=5e-4 elastic2d="both" damping=1e-3`, `integrator="discrete"`, dt = 2 ms. Dropped from 0.4 m onto a plane and a 0.2×0.6×0.2 m box, and run for 0.6 s of sim time. All runs stayed finite with no warnings.
- **DeepMind models.** `poncho.xml`, `drape.xml` and `pinch.xml` from `model/flex` on `main`, each run for 300 steps.
- **Newton.** `newton[examples]` 1.9.0 and Warp 1.20.1 in a separate venv. Command: `python -m newton.examples cloth_franka --device cpu --viewer null --num-frames 60 --benchmark 600`. The shirt mesh has 6,436 vertices and 12,736 triangles.
- **Pinch test.** Settle 0.5 s, then lift to −0.05 (clamped to about −0.03), close the grasp (0.16–0.30) for 1.5 s, lift to 0.30 for 3 s. Measured the highest cloth vertex z.
