# Human egocentric video as a foundation for our folding robot (as of 2026-12-12)

Scope: can first-person (egocentric) human video teach our robot to fold? Our robot is two SO-101 arms (5-DOF plus a parallel gripper each, about 0.35 m reach) with a fixed egocentric stereo head (90° FOV, 6.5 cm baseline) and no wrist cameras. This doc covers which methods exist, what they report on cloth, which datasets and hand trackers are usable, what LeRobot supports, and the embodiment gaps others hit. It ends with the cheapest test that could falsify the idea.

Every claim links to a primary source. "Unverified" means I could not confirm it from a primary source. "Inference" marks my own conclusion. Companion docs: [vla-model-choice.md](vla-model-choice.md), [0004](../decisions/0004-perception.md) (the `ego` head pose was chosen to keep this option open).

## TL;DR

- **The approach that works is family (c): track the 3D hand, turn it into a gripper action, and co-train with robot data.** Representation pretraining (R3M, VC-1) and latent actions (LAPA, GR00T) need GPU-scale pretraining and give no measured gain we could reproduce on Colab (inference).
- **Cloth results exist, but they are modest, and none uses a 5-DOF arm:**
  - EgoMimic t-shirt folding: 73% → **88%** success when human data is added to the same model ([arXiv 2410.24221](https://arxiv.org/html/2410.24221), Table III).
  - EgoZero towel fold with no robot data: **10/15**. A hand-coded affordance baseline also scored 10/15 ([arXiv 2505.20290](https://arxiv.org/html/2505.20290)).
  - EgoMirror Fold Towel: 9/20 with real robot demos vs **13/20** with converted human demos. Fold Clothes: 10/20 for both ([arXiv 2611.35934](https://arxiv.org/html/2611.35934)).
- **Robot data was still needed in almost every co-training result:** 20–430 robot demos per task. Zero-robot-data systems (EgoZero, HumanEgo, Phantom) replace robot data with stereo Aria SLAM, RGB-D, and point-based policies.
- **Hand-tracking quality decides everything.** In one study the same policy reached 95% with Aria's stereo hand tracking, at most 45% with monocular WiLoR, and **0% with MediaPipe** ([HumanEgo, arXiv 2605.24934](https://arxiv.org/html/2605.24934), App. H.1). Our stereo head is an asset here (inference).
- **Two SO-arm papers already exist:**
  - EasyMimic, on a 6-DOF SO100-Plus: robot-only 0.51 vs co-training **0.88** ([arXiv 2602.11464](https://arxiv.org/html/2602.11464)).
  - Hand shadowing on an SO-ARM101: 86.7% replay success, but 9.3% in the wild because of hand occlusion. It also flags the robot's ~300 mm reach as about half a human's ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)).
- **LeRobot has no human-video ingestion and no latent-action training.** It does ship joint↔end-effector processors (FK/IK via Placo and a URDF) and relative actions ([action representations](https://huggingface.co/docs/lerobot/action_representations), [phone teleop](https://huggingface.co/docs/lerobot/phone_teleop)).
- **Record now:** absolute joint positions as the action (LeRobot default), plus the head-to-base extrinsic and URDF version, so end-effector pose can be computed exactly later. The shared human/robot action must be **end-effector position + gripper in the head-camera frame** (inference, §7).

## 1. Methods, by family

Families: (a) visual representation pretraining; (b) latent actions from unlabeled video; (c) explicit 3D hand/wrist tracking used as actions, co-trained with robot data; (d) human video only (no robot demos).

### 1.1 Overview

| Method | Date | Family | Capture hardware | Robot | Robot data still needed | Gain vs robot-only |
|---|---|---|---|---|---|---|
| [R3M](https://arxiv.org/abs/2203.12601) | 2022-03 | a | Ego4D video | Franka, real | 20 demos per task | ">20%" over scratch, ">10%" over CLIP/MoCo in 12 sim tasks |
| [VC-1](https://arxiv.org/abs/2303.18240) | 2023-03 | a | >4,000 h egocentric video + ImageNet | 17 sim tasks | Standard per task | Better on average, **not on every task**; >10,000 GPU-hours |
| [LAPA](https://arxiv.org/abs/2410.11758) | 2024-10 | b | Internet / human manipulation video | Not stated in abstract | "Small-scale" robot data | Claims to beat a VLA trained on robot actions; numbers unverified (abstract only) |
| [GR00T N1](https://arxiv.org/html/2503.14734) | 2025-03 | b | Ego4D, Ego-Exo4D, EPIC-KITCHENS, HOI4D, HoloAssist, others | Humanoids, arms | Fine-tune per embodiment | No ablation isolating human video found |
| [EgoMimic](https://arxiv.org/html/2410.24221) | 2024-10 | c | Aria glasses (human **and** robot head) | 2× ViperX 6-DOF, parallel gripper, wrist D405s | 270–430 demos per task | Laundry 73% → 88%; bowl 68 → 128 points |
| [MT-π](https://arxiv.org/html/2501.06994) | 2025-01 | c | Third-person RGB, no extrinsics needed | Not named; two calibrated cameras at test | 25 demos per task | Fold Cloth 18/20 vs ACT 14/20, DP 7/20 |
| [HAT / PH2D](https://arxiv.org/html/2503.13441) | 2025-03 | c | Vision Pro; Quest 3/AVP + ZED Mini (<$700) | Unitree H1, Inspire hands, actuated neck | 250–400 demos per task | OOD 59/170 → 101/170; ID 42/60 → 49/60 |
| [Phantom](https://arxiv.org/html/2503.00779v1) | 2025-03 | d | **Third-person** RGB-D | Franka, Kinova | 0 | Up to 0.92 zero-shot; Tie Rope 0.64 |
| [DexWild](https://arxiv.org/html/2505.07813) | 2025-05 | c | Mocap glove + palm stereo cameras + head or tripod tracking camera | xArm + LEAP hand | 1,395 robot demos, ratio 1:2 | In-the-wild 28.5% → 75.1% |
| [EgoZero](https://arxiv.org/html/2505.20290) | 2025-05 | d | Aria glasses; stationary iPhone at test | Franka, parallel gripper | 0 | 70% average over 7 tasks; image-based baseline 0/15 |
| [EgoVLA](https://arxiv.org/html/2507.12440) | 2025-07 | c | HOI4D, HOT3D, HoloAssist, TACO | **Sim only**: H1 + Inspire hands | 100 demos per task | Short-horizon seen SR 64.6 → 77.8; zero-shot 0% |
| [π0.5 human→robot](https://arxiv.org/html/2512.22414) | 2025-12 | c | Head camera, optional wrist cameras; ~14 h | ARX, mobile ARX | 50/50 mix with nearest robot task | Spice 32 → 71%, Dresser 25 → 50%, Bussing 53 → 63% |
| [EasyMimic](https://arxiv.org/html/2602.11464) | 2026-02 | c | Consumer RGB (fixed + wrist); <$300 | **SO100-Plus (6-DOF)**, single arm | 20 demos per task | Average 0.51 → 0.88 |
| [EgoScale](https://arxiv.org/html/2602.16710) | 2026-02 | c | 20,854 h egocentric (incl. EgoDex) | Galaxea R1Pro, 22-DOF hands | ~4 h mid-train + 100 demos per task | ~54% average improvement; one-shot Fold Shirt 0.88 |
| [Hand shadowing](https://arxiv.org/html/2603.11383) | 2026-03 | d (replay, no policy) | RealSense D435i on 3D-printed glasses | **SO-ARM101**, single arm | 0 | 86.7% replay vs ACT 92% (50 teleop episodes) |
| [EgoVerse](https://arxiv.org/html/2604.07607) | 2026-04 | c (dataset) | Aria Gen 1, stereo fisheye rigs, iPhone on head strap | 2× ARX5 (parallel), G1 | 300 demos (fold-clothes, Robot A) | "Up to 30%"; no fold-clothes rollout numbers found |
| [HumanEgo](https://arxiv.org/html/2605.24934) | 2026-05 | d (+c study) | Aria Gen 1 | WidowX, parallel gripper | 0 | 92.5% vs ACT-on-30-min-teleop 51.2% |
| [EgoKit](https://arxiv.org/abs/2605.16797) | 2026-05 | tooling | Phones, iPads, glasses, XR headsets | Sim (HumanEgo replica) | 0 | 60–74% in sim, about the same as Aria data |
| [Ego Guidance](https://arxiv.org/html/2611.13685) | 2026-11 | a (future-feature prediction) | Ego4D | AgileX bimanual | DROID + internal | Robot-only numbers only in a figure (unverified) |
| [EgoMirror](https://arxiv.org/html/2611.35934) | 2026-11 | c (video generation) | PICO 4 Ultra stereo | Agibot G1, head + wrist cameras | 0 for the policy; generator trained via reverse synthesis | Average 52% → 57% |

### 1.2 How the hand becomes a gripper (family c/d)

| Method | Position | Orientation | Gripper open/close |
|---|---|---|---|
| EgoMimic | Hand pose from Aria MPS → shared pose head; robot is driven by a **joint** head | Pose | **Not from human data**: learned only from robot joint loss ([arXiv 2410.24221](https://arxiv.org/html/2410.24221)) |
| π0.5 human→robot | 17 keypoints/hand; EE from palm, middle and ring keypoints; relative transforms | Yes | Not estimated; learned from robot data only ([arXiv 2512.22414](https://arxiv.org/html/2512.22414)) |
| EgoZero | Thumb + index points as the action itself | Implicit | Thumb–index distance threshold ([arXiv 2505.20290](https://arxiv.org/html/2505.20290)) |
| Phantom | Thumb–index midpoint | Plane through thumb and index | Distance; bottom 20th percentile = closed ([arXiv 2503.00779](https://arxiv.org/html/2503.00779v1)) |
| HumanEgo | Fingertip midpoint ("virtual parallel jaw") | Frame from MCP joints (stable during pinch) | Normalized distance, binarized ([arXiv 2605.24934](https://arxiv.org/html/2605.24934)) |
| EasyMimic | Thenar eminence center | Plane fit to 5 keypoints | Thumb–index distance clipped to [0,1] ([arXiv 2602.11464](https://arxiv.org/html/2602.11464)) |
| Hand shadowing (SO-101) | Damped-least-squares IK, **position prioritized** because 5-DOF cannot match 6-DOF pose | Partial | Thumb–index geometry with fallbacks ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)) |

**Common tricks:** separate Z-score normalization for human and robot actions ([EgoMimic](https://arxiv.org/html/2410.24221), [DexWild](https://arxiv.org/html/2505.07813)). Slowing human actions 4× ([EgoMimic](https://arxiv.org/html/2410.24221), [HAT](https://arxiv.org/html/2503.13441)) or 0.3× time-stretch ([garment repo](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation)). Masking or overlaying the hand/arm in images (EgoMimic ablation: 128 → 112 without line overlay, → 95 without overlay and mask).

## 2. Cloth, garment and towel results

| Source | Task | Embodiment | Human / robot data | Result |
|---|---|---|---|---|
| [EgoMimic](https://arxiv.org/html/2410.24221) Table II–III | T-shirt: right sleeve, left sleeve, fold in half; 90×60 cm, ±30° | Bimanual ViperX, parallel | 590 demos (100 min) / 430 demos (300 min) | ACT 55%; same model without human 73% (104 pts); **with human 88% (114 pts)**. Unseen shirt colours: ACT 25%, EgoMimic 85% |
| [EgoZero](https://arxiv.org/html/2505.20290) | Fold towel (lift near end onto far end) | Franka, parallel | 100 human demos (~20 min) / 0 | **10/15**; affordance baseline 10/15; image policy 0/15 |
| [EgoMirror](https://arxiv.org/html/2611.35934) | Fold Towel; Fold Clothes | Agibot G1, head + 2 wrist cameras | 50 converted human / 50 real per task | Towel 9/20 → **13/20**; Clothes 10/20 → 10/20 |
| [MT-π](https://arxiv.org/html/2501.06994) Table II | Fold Cloth | Two third-person cameras | Human + 25 robot demos | **18/20** vs ACT 14/20, DP 7/20 |
| [DexWild](https://arxiv.org/html/2505.07813) | Bimanual Clothes Folding, in-the-wild extreme | xArm + LEAP dexterous hands | 1,124 / 290 | 19.8% → **74.0%** |
| [EgoScale](https://arxiv.org/html/2602.16710) | One-shot Fold Shirt; Shirt Rolling | 22-DOF hands | 100 aligned human + **1** robot demo | Fold Shirt 0.88 |
| [EgoVerse](https://arxiv.org/html/2604.07607) | fold-clothes | 2× ARX5 | 2–8 h human / 300 robot (3.0 h) | Offline MSE only; **no rollout numbers found** |
| [Garment repo](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation) | T-shirt flatten / fold | 2× reBot B601 6-DOF, parallel; HandUMI grippers, fixed RGB-D | — | **Folding "not achieved"**; replay drags the shirt; no success rates. Docs PolyForm Noncommercial; code private |

**Inference:** no cloth result uses a 5-DOF arm, a fixed head with no wrist cameras, or a $500 budget. The towel fold is the easiest cloth task in this table, and EgoZero shows a scripted grasp-and-carry baseline matches its learned policy on it. A towel fold may not need human video at all.

## 3. Datasets

| Dataset | Size | 3D hand pose | Camera pose | Cloth / laundry clips | License | Download / access |
|---|---|---|---|---|---|---|
| [Ego4D](https://arxiv.org/abs/2110.07058) | 3,670 h, 931 wearers | No (beyond derived sets) | Not standard | A "laundry" activity is listed in the [supplement](https://www.cs.utexas.edu/~grauman/papers/ego4d-supp-cvpr2022.pdf); **count unverified** | Signed agreement; covers "research purposes and commercial use", redistribution restricted ([Ego-Exo4D getting started](https://docs.ego-exo4d-data.org/getting-started/)) | Sign at lab22.ai, ~48 h approval, 14-day AWS keys; primary set ~7.1 TB, full 30+ TB ([docs](https://ego4d-data.org/docs/start-here/)) |
| [Ego-Exo4D](https://docs.ego-exo4d-data.org/) | 1,286 h (221 ego-hours), 5,035 takes | Yes (3D body and hand pose; GT vs estimated unverified) | SLAM cameras + point clouds | None listed (cooking, bike repair, health, sports, music) | Same agreement as Ego4D | Recommended set ~14 TiB ([getting started](https://docs.ego-exo4d-data.org/getting-started/)) |
| [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2025) | 100 h | No | No (IMU only) | Kitchen only | **CC BY-NC 4.0**; commercial by email | ~740 GB–1.1 TB; Data.Bris or torrent |
| [EgoDex](https://arxiv.org/html/2505.11709) | **829 h**, 338k episodes, 194 tasks | Yes, 25 joints/hand, 30 Hz (ARKit) | Yes, 30 Hz | Tasks `fold_stack_unstack_unfold_cloths`, `basic_fold`; counts not given. Towel folding cited as a heavy-occlusion case | **CC-BY-NC-ND** ([repo](https://github.com/apple/ml-egodex)) | Direct `curl`, no sign-up; 5×300 GB train + **16 GB test** + 200 GB extra |
| [HOI4D](https://hoi4d.github.io/) | 2.4M RGB-D frames, 4,000+ sequences | Yes | Camera parameters file | 16 categories; cloth unverified | CC BY-NC 4.0 | OneDrive / Baidu |
| [HOT3D](https://github.com/facebookresearch/hot3d) | 833 min ([per EgoVLA](https://arxiv.org/html/2507.12440)) | Yes (UmeTrack, MANO) | Yes (headset) | Rigid objects only | HOT3D agreement + MANO/SMPL-X licenses; API Apache-2.0 | Sign-up, 14-day links |
| [ARCTIC](https://github.com/zc-alexfan/arctic) | 2.1M images, 1 ego + 8 allocentric views | Yes (MANO, mocap) | Yes (implied by mocap; unverified) | Articulated objects; no cloth | **Non-commercial** | Account required |
| [EgoVerse](https://arxiv.org/html/2604.07607) | 1,362 h, ~80k episodes | Yes, 21 keypoints/hand | Yes, 6-DoF SLAM | fold-clothes task (16 demonstrators × 16 scenes) | **Unverified** | EgoDB (S3 + Postgres); public download path unverified |
| [HoloAssist](https://arxiv.org/html/2507.12440) | 166 h, bimanual, noisy hand labels | Yes | — | Unverified | Unverified | Unverified |

**Inference:**
- For a hobby project, **EgoDex is the only practical public source** with cloth folding, 3D hands and camera pose, and no sign-up. Its 16 GB test split is enough to inspect folding clips before committing 1.5 TB.
- CC-BY-NC-ND forbids sharing derivatives, so a converted LeRobot version should not be pushed to a public Hub repo. Keep it private.
- EgoDex was captured with Vision Pro: head height, moving head, and a different FOV from our head (gap, §6).

## 4. Hand pose estimators

| Estimator | Input | 3D accuracy | Speed | License | Notes |
|---|---|---|---|---|---|
| [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) | Monocular RGB | "World" landmarks in metres, **relative to the hand centre** (no absolute depth) | 17.1 ms on a Pixel 6 CPU (full model) | Apache-2.0 ([repo](https://github.com/google-ai-edge/mediapipe)) | Laptop CPU OK. In HumanEgo: 66.5% detection, **0% task success** ([App. H.1](https://arxiv.org/html/2605.24934)). Lab detection 62.8% on SO-101 glasses ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)) |
| [HaMeR](https://github.com/geopavlakos/hamer) ([paper](https://arxiv.org/abs/2312.05251)) | Monocular RGB | FreiHAND PA-MPJPE 6.0 mm; HO3D 7.7 mm ([WiLoR Table 3–4](https://arxiv.org/html/2409.12259v2)) | Not published; large ViT, CUDA install | Code MIT; needs **MANO** (registration, own license) | Used by Phantom, EasyMimic, EgoZero. Colab GPU realistic, laptop CPU slow (inference) |
| [WiLoR](https://github.com/rolpotamias/WiLoR) ([paper](https://arxiv.org/html/2409.12259v2)) | Monocular RGB | FreiHAND 5.5 mm; HO3D 7.5 mm | Detector 138–175 FPS on RTX 4090; full pipeline not published | Models **CC-BY-NC-ND**; MANO + Ultralytics licenses | Monocular depth offset 5–11 cm → ≤45% success in HumanEgo |
| [HaWoR](https://arxiv.org/abs/2501.02973) | Monocular ego video | World-space hands + camera trajectory | InfiniHand reports ~11.9 FPS, "more than twice" HaWoR ([arXiv 2609.35743](https://arxiv.org/pdf/2609.35743)) | Unverified | Built for moving egocentric cameras |
| [StereoHand](https://arxiv.org/abs/2611.36203) | **Calibrated egocentric stereo** | Abs-MPJPE 16.24 mm vs 161.05 mm for a monocular baseline | Not reported | Code/license unverified | Closest to our 6.5 cm stereo head |
| Aria MPS | Aria stereo SLAM cameras | 1–2 cm error, enough to block precision tasks ([EgoZero](https://arxiv.org/html/2505.20290)) | Cloud service | Aria programme | Not available to us |

**Note:** PA-MPJPE removes scale and global position, so it says nothing about the absolute 3D error that matters for a robot action.

**Inference:** run MediaPipe 2D keypoints on **both** eyes of our stereo head and triangulate. That is CPU-only and Apache-licensed, and stereo removes the depth ambiguity that sank monocular WiLoR. Triangulation precision at 6.5 cm baseline and ~0.4–0.6 m range is unmeasured (Open question 2).

## 5. LeRobot support (v0.5–0.7)

| Feature | Status | Source |
|---|---|---|
| Human-video ingestion (MANO, Aria, EgoDex readers) | **None found.** No docs page, and no issue or PR found by search | [docs toctree](https://github.com/huggingface/lerobot/blob/main/docs/source/_toctree.yml) |
| End-effector action space | Yes. `ForwardKinematicsJointsToEE` / `InverseKinematicsEEToJoints` on `RobotKinematics` (Placo/Pinocchio). URDF not shipped: copy `so101_new_calib.urdf` from SO-ARM100 | [action representations](https://huggingface.co/docs/lerobot/action_representations), [phone teleop](https://huggingface.co/docs/lerobot/phone_teleop) |
| EE recording | Phone teleop `record.py` "saves absolute end effector observations and actions" (`action.ee.*`, `observation.state.ee.*`); `EEBoundsAndSafety` clamps workspace | [phone teleop](https://huggingface.co/docs/lerobot/phone_teleop) |
| Relative actions | `RelativeActionsProcessorStep` / `AbsoluteActionsProcessorStep`; joint or EE space; used by π0/π0.5/GR00T | [action representations](https://huggingface.co/docs/lerobot/action_representations), [groot](https://huggingface.co/docs/lerobot/groot) |
| Latent-action pretraining (LAPA-style) | **None.** Only indirectly: GR00T N1.7 was pretrained on "internet-scale video data", but it needs an NVIDIA GPU | [groot](https://huggingface.co/docs/lerobot/groot) |
| Custom features in a dataset | Datasets accept arbitrary named features, so a human episode with `action.ee.*`, no joint state and a padded wrist image is storable. Whether training scripts mask a missing action head per sample is unverified (inference) | [feature_utils.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/feature_utils.py) |

**Inference:** EgoMimic-style co-training needs custom code: two action heads (EE for both, joints for robot only) and per-source normalization. In LeRobot this means writing your own policy, or adding a head to ACT.

## 6. Embodiment gaps others report

| Gap | What they saw | How they handled it |
|---|---|---|
| **Head motion** | Human heads move; robot cameras are fixed or slow | EgoMimic: human action chunks moved into the **current** camera frame with SLAM; robot uses a fixed calibrated frame ([arXiv 2410.24221](https://arxiv.org/html/2410.24221)). π0.5: head poses projected into each chunk's first frame ([arXiv 2512.22414](https://arxiv.org/html/2512.22414)). HumanEgo: one frame per episode at manipulation onset; walking and turning segments cut ([arXiv 2605.24934](https://arxiv.org/html/2605.24934)). HAT: operators sit upright; whole-body motion lowered success 21/40 → 18/40 ([arXiv 2503.13441](https://arxiv.org/html/2503.13441)). EgoZero: stationary iPhone at test ([arXiv 2505.20290](https://arxiv.org/html/2505.20290)) |
| **Camera viewpoint** | Phantom: camera height and angle must match between demo and deployment ([arXiv 2503.00779](https://arxiv.org/html/2503.00779v1)) | EgoMimic mounts the **same Aria glasses** on the robot |
| **Reach / workspace** | SO-ARM101 reach ~300 mm, about half a human arm ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)); EgoMimic pose gap mostly in y (left–right) | Separate normalization per embodiment; staying in a reachable zone |
| **DOF** | 5-DOF cannot match a 6-DOF hand pose ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)); EgoMimic's 6-DOF arms hit Cartesian singularities, so it controls in joints | Position-priority IK; joint-space control head |
| **Grasp type** | Only pinch grasps transfer to parallel jaws ([Phantom](https://arxiv.org/html/2503.00779v1)); grasps rarely labelled; premature release ([EasyMimic](https://arxiv.org/html/2602.11464)); grabbing one side of the shirt ([EgoMimic Fig. 6](https://arxiv.org/html/2410.24221)) | Gripper learned from robot data only (EgoMimic, π0.5) or from thumb–index distance |
| **Hand occlusion** | Main SO-101 limitation: 86.7% → 9.3% in the wild ([arXiv 2603.11383](https://arxiv.org/html/2603.11383)); towel folding degrades EgoDex tracking ([arXiv 2505.11709](https://arxiv.org/html/2505.11709)) | Excluding occluded tiles; Aria multi-camera tracking |
| **Speed** | Human jaw-tip p95 0.93 m/s, too fast for the arms ([garment repo](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation)) | Slow human data 3–4× |
| **Strategy mismatch** | Co-training **hurt** Robot B when its robot demos used a different strategy from the humans ([EgoVerse](https://arxiv.org/html/2604.07607)) | Hypothesis only |
| **Pretraining scale** | Human→robot transfer only appears after broad pretraining; possible negative transfer before ([arXiv 2512.22414](https://arxiv.org/html/2512.22414)) | Use a large pretrained VLA |

**Inference for us:**
- A towel fold is a two-hand pinch-and-carry, which is the grasp type that transfers best.
- Reach is the hard gap. A human folds a 40–50 cm towel with arms far outside a 0.35 m SO-101 envelope.
- The π0.5 result warns that SmolVLA-scale pretraining may be too small for implicit transfer.

## 7. Implications for this project

### 7.1 What to record now (cheap, reversible)

1. **Keep absolute joint positions as the action and state** (LeRobot default; [vla-model-choice §3.2](vla-model-choice.md)). Every VLA we plan to use is set up for joints.
2. **Add EE pose as a derived feature, not a replacement:**
   - Store the URDF version, the calibration, and the **head-camera-to-base extrinsics** with each dataset.
   - `ForwardKinematicsJointsToEE` then gives `observation.state.ee.*` and `action.ee.*` later at zero cost.
   - In MuJoCo the extrinsic is exact. On the real rig, measure it once with an ArUco tag as EgoZero did (inference).
3. **Shared human/robot action = gripper position (x, y, z) in the head-camera frame + gripper opening, plus orientation only where the 5-DOF arm can follow it.** Every family-c method uses an EE/keypoint space for the human part (§1.2), and a 5-DOF arm forces position priority (inference).

### 7.2 Cheapest falsification sequence (in order; stop at the first failure)

The hypothesis is "human egocentric video can teach our SO-101 setup to fold". Each step is cheaper than the next and can kill it.

1. **Kinematic feasibility in MuJoCo (free, laptop).**
   - Record about 10 of your own towel folds with the robot's stereo head on its stand, sitting where the robot would. This removes head motion and viewpoint gaps (inference from §6).
   - Triangulate MediaPipe keypoints from both eyes. Map them to the fingertip midpoint and thumb–index distance (as in [HumanEgo](https://arxiv.org/html/2605.24934)). Time-stretch 3–4×.
   - Solve position-priority IK for the SO-101 in MuJoCo.
   - **Falsified if** fewer than ~80% of grasp-phase frames are reachable within 2 cm. The threshold is an inference from EgoZero's 1–2 cm precision limit. Fallback: fold a smaller towel, or move the arms closer together.
2. **Tracking accuracy (free).** Place the fingertip pinch on 10–20 known board points and compare triangulated positions.
   - **Falsified if** absolute error exceeds ~2 cm, or detection fails often during the grasp (occlusion by cloth).
   - Monocular-level errors of 5–11 cm sank HumanEgo's transfer.
3. **Open-loop replay on the sim towel, then the real towel.** Replay the retargeted trajectories with a scripted gripper close at the pinch distance threshold.
   - This is a weak positive test: [hand shadowing](https://arxiv.org/html/2603.11383) got 86.7% on pick-place, while the [garment repo](https://github.com/physical-ai-robot-learning/egocentric-garment-manipulation) only dragged shirts.
   - But **failure here is strong evidence** against direct transfer.
4. **Matched-budget co-training on the real robot**, only after the arms exist. Copy HumanEgo's App. H.2 design: fix total collection time (e.g. 30 min) and vary the human share at 0 / 50 / 100%.
   - Train ACT with an extra EE head, or a point/keypoint policy like EgoZero.
   - Run 20 trials per arm.
   - **Falsified if** 50% human is not better than 0% human by more than noise. With 20 trials, only a gap of about 25+ points is clearly real (inference, binomial).
5. **Only then** try public video (the EgoDex fold tasks, 16 GB test split first), with SmolVLA or X-VLA as the backbone.

**Do not start with** Ego4D or EPIC-KITCHENS representation pretraining, or with latent actions. VC-1 found no universal gain, GR00T's latent-action benefit is not isolated, and both need GPU-scale pretraining (inference from §1.1).

**Scripted-baseline control:** in sim, compare against the existing scripted fold. EgoZero's affordance baseline tied its learned towel fold at 10/15, so human video must beat a hand-coded fold to be worth it (inference).

## Open questions

1. How many EgoDex episodes are in `basic_fold` and `fold_stack_unstack_unfold_cloths`, and how often is the hand lost under the towel? This needs the 16 GB test split.
2. What is the absolute triangulation error of MediaPipe on our 6.5 cm, 90° stereo head at 0.4–0.6 m? Is StereoHand's code released, and under what license?
3. What fraction of a human towel fold is reachable by two SO-101s at 0.35 m? This is the step-1 measurement above.
4. Does any LeRobot policy accept per-sample masked action heads (human episodes without joint actions), or must ACT be forked?
5. How many Ego4D videos carry the laundry scenario label? This needs annotation metadata from a signed agreement.
6. Exact LAPA real-robot numbers, and whether any GR00T paper ablates human video. Only abstracts were confirmed here.
7. EgoVerse fold-clothes rollout success, and the dataset's license and public availability.
8. Do X-VLA or SmolVLA pretraining mixes contain any human video? Not checked here.
