# VLA model choice: SmolVLA setup, open robot foundation models, and what to train (as of 2026-12-12)

Scope: how to fine-tune SmolVLA correctly with current LeRobot, which other open models could fit our case, and in what order to train them. Our case is two SO-101 arms (12-dim state and action), a fixed egocentric stereo head (90° FOV) with no wrist cameras, about 500 scripted MuJoCo demos at about 10 Hz, Colab training (200 compute units a month), and inference on an Intel Iris Xe laptop with no NVIDIA GPU.

Every claim links to a primary source. "Unverified" means I could not confirm it from a primary source. "Inference" marks my own conclusion. Facts already in [cloth-folding-robot-landscape.md](cloth-folding-robot-landscape.md) are not repeated unless they changed. Companion decisions: [0003](../decisions/0003-continuous-control-policy.md), [0004](../decisions/0004-perception.md), [0006](../decisions/0006-robot-and-compute.md).

Current LeRobot: **v0.7.1, released 2026-12-10**. v0.7.0 (2026-11-05) removed `lerobot.async_inference` in favour of `lerobot-policy-server` plus `lerobot-rollout --inference.type=remote`, replaced W&B with Trackio, and made the extra image augmentations actually run ([releases](https://github.com/huggingface/lerobot/releases), [v0.7.0 notes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0)).

## TL;DR

- **SmolVLA works with our robot, but our sensor setup removes most of what its pretraining gives.**
  - What it was pretrained on: SO-100 single arms (6-dim), 30 fps, and cameras mapped to top / wrist / side slots ([paper](https://arxiv.org/abs/2506.01844), [blog](https://huggingface.co/blog/smolvla)).
  - What we have: two arms (12 dims), 10 Hz, two near-identical head views, no wrist camera, and rendered images.
  - Each mismatch is technically supported. State and action are zero-padded to 32 dims, and the loss is cut back to our 12 ([config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py), [modeling](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py)). Cameras are matched to its slots with `--rename_map` ([docs](https://huggingface.co/docs/lerobot/rename_map)).
  - But each mismatch moves us away from the data behind its measured pretraining gain: 51.7% without pretraining vs 78.3% with it, on SO-100 tasks ([paper Table 5](https://arxiv.org/abs/2506.01844)). (Inference.)
- **The setup changes that matter most, in order:**
  1. Record at **30 fps**, in sim and on the real robot.
  2. Add **two cheap wrist cameras**, and use one head image (the left eye) as the "top" view.
  3. Use **LeRobot's `bi_so_follower` joint names and units** in sim, so sim and real datasets merge.
  4. Put the **strategy in the language prompt** ("push" or "pull").

  Details are in §3.
- **New and directly relevant: the LeHome Challenge (ICRA 2026) used exactly our robot for cloth folding.** It was bimanual SO-101 garment folding in LeRobot v3 format:
  - **Sim dataset:** 1,000 episodes, 30 fps, 12-dim, cameras top + left wrist + right wrist ([dataset](https://huggingface.co/datasets/lehome/dataset_challenge_merged)).
  - **Real dataset:** 500 episodes at 20 fps, cameras two wrists + front ([dataset](https://huggingface.co/datasets/lehome/dataset_challenge_real)). Both are Apache-2.0.
  - **Results:** one team found SmolVLA best among ACT, Diffusion, X-VLA and LingBot, at 40.0% on the private validation set ([write-up](https://cwoodhayes.github.io/projects/lehome-challenge-2026/)). The winner used a π0.5-based policy plus RL ([arXiv 2606.27163](https://arxiv.org/abs/2606.27163), [model card](https://huggingface.co/IliaLarchenko/lehome_real)).
  - **Winner's method (read 2026-12-12, from [arXiv 2606.27163](https://arxiv.org/html/2606.27163) v3):**
    - **Placings:** 1st in sim (79.63%, 62 teams), 2nd on the real robot (865 vs 895).
    - **RL in sim only:** the policy's own rollouts in Isaac Sim, about 12,500 episodes kept. Training data was sampled in proportion to e^advantage (AWR through the sampler), with RECAP-style advantage conditioning. The model's own success head served as the value function. The reward was binary, with a 0.5 mid-fold checkpoint. No PPO, no residual policy.
    - **Real robot: no RL.** Instead, 471 DAgger episodes (foot-pedal takeovers) plus 321 teleop episodes.
    - **Compute:** one H200 (about 300k steps, batch 192) plus RTX PRO 6000 rollout machines; about 3 months of work.
    - **No ablations:** the author calls it "an engineering case study, not a controlled experiment", so RL's contribution is unmeasured.
    - **Cameras:** top plus two wrists.
    - **Bug to avoid:** LeRobot 0.4.x switched SO-101 joint state from normalized values to degrees (§9.11).
- **Compute:**
  - **Training:** SmolVLA needs about 10–16 GB at batch 8. That fits a Colab **L4** (24 GB). A **T4** is borderline: LeRobot lists T4 jobs as "ACT only", and a T4 has no bf16 ([HW guide](https://huggingface.co/docs/lerobot/hardware_guide), [accelerators](https://huggingface.co/docs/lerobot/torch_accelerators)).
  - **Laptop inference:** this is the real bottleneck. Measured SmolVLA latency per chunk: **2.1 s on an 8-thread i9-14900HX CPU**, 3.7 s round trip on a Ryzen 7 6850HS, and **0.39 s (P90) on an Intel Arc iGPU via OpenVINO**, all with the vla.cpp runtime ([arXiv 2606.08094](https://arxiv.org/abs/2606.08094)). No Iris Xe number exists. LeRobot supports Intel iGPUs through PyTorch's XPU backend ([accelerators](https://huggingface.co/docs/lerobot/torch_accelerators)).
- **The model landscape changed a lot in 2026. LeRobot now ships 30+ policies (§2.3).**
  - **Physical Intelligence:** still no open π0.6/π0.7. openpi's news stops at Sept 2025 ([openpi](https://github.com/Physical-Intelligence/openpi)).
  - **GR00T:** latest is **N1.7** (3.1B, tagged 2026-04-18) ([releases](https://github.com/NVIDIA/Isaac-GR00T/releases)).
  - **Hugging Face:** no official SmolVLA successor.
  - **X-VLA-0.9B** is the most interesting alternative. It is Apache-2.0 and LeRobot-native, has a built-in `so101_bimanual` action mode, and has the strongest open cloth-folding result: about 100% success and 33 folds/h after 1,200 demos ([LeRobot X-VLA](https://huggingface.co/docs/lerobot/xvla), [arXiv 2510.10274](https://arxiv.org/html/2510.10274v1)).
- **Recommended order:**
  1. ACT, as planned.
  2. SmolVLA, but with the §3 setup.
  3. **X-VLA instead of π0.5** as the third model.
  4. π0.5 LoRA only once there is an NVIDIA GPU for deployment.

  **Contradicts the current plan:** 10 Hz recording and head-only stereo both work against SmolVLA. π0.5 should not be the default third step on this hardware.

## 1. Fine-tuning SmolVLA with current LeRobot

### 1.1 Dataset format and required features

| Item | Requirement | Source |
|---|---|---|
| Format | **LeRobotDataset v3.0** (`CODEBASE_VERSION = "v3.0"`). It is in lerobot ≥ 0.4.0. v2.1 converts with `python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=...` | [dataset_metadata.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/dataset_metadata.py), [v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) |
| Layout | Parquet shards (many episodes per file), MP4 per camera, `meta/info.json` (schema, fps), `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/` | [v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) |
| Writing from sim | `LeRobotDataset.create(...)` → `add_frame(frame)` per step → `save_episode()` → **`finalize()` before `push_to_hub()`**. Without it, the Parquet files are corrupt | [v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) |
| Per-frame keys | `observation.state`, `action`, `observation.images.<name>`, plus a **required `task` string**. `timestamp`, `frame_index`, `episode_index`, `index` and `task_index` are filled in automatically, and passing them yourself is rejected | [feature_utils.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/datasets/feature_utils.py) |
| Bimanual SO naming | `bi_so_follower` prefixes each motor with `left_`/`right_`, for example `left_shoulder_pan.pos` … `right_gripper.pos`. Motors: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper | [bi_so_follower.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/bi_so_follower/bi_so_follower.py), [so_follower.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) |
| Units | Body joints are `RANGE_M100_100` by default, or `DEGREES` with `use_degrees`. The gripper is `RANGE_0_100` | [so_follower.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) |
| Augmentation | Applied at training time only (`--dataset.image_transforms.enable=true`). Since v0.7.0, noise, blur, shadow and the other photometric transforms really apply; before that they silently did nothing | [v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), [v0.7.0](https://github.com/huggingface/lerobot/releases/tag/v0.7.0) |

**Inference:** have the MuJoCo recorder write exactly the `bi_so_follower` keys and units. Then sim and real teleop datasets share one schema and one set of normalization stats, and LeRobot's merge tools apply to both.

### 1.2 What the pretrained `smolvla_base` expects

| Property | Value | Source |
|---|---|---|
| Params | 450M (450,046,176 in safetensors); action expert about 100M | [model card](https://huggingface.co/lerobot/smolvla_base), [paper](https://arxiv.org/abs/2506.01844) |
| Backbone | SmolVLM2-500M-Video-Instruct, first 16 LLM layers only, VLM frozen | [config.json](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json), [paper](https://arxiv.org/abs/2506.01844) |
| Camera slots | `observation.images.camera1`, `camera2`, `camera3` (stored as 3×256×256 in the config) | [config.json](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json) |
| Slot meaning | Pretraining mapped views to OBS_IMAGE_1 = top-down, OBS_IMAGE_2 = wrist, OBS_IMAGE_3+ = other views. Extra views were dropped | [blog](https://huggingface.co/blog/smolvla), [paper](https://arxiv.org/abs/2506.01844) |
| Image processing | Each image is resized with padding to **512×512** (aspect ratio kept, zero pad) and scaled to [-1, 1]. **64 visual tokens per frame**, global image only, no tiling | [modeling](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py), [paper](https://arxiv.org/abs/2506.01844) |
| Observation history | `n_obs_steps = 1`: the current frame only | [config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py) |
| State / action | Base config is **6-dim** (one SO-100 arm). `max_state_dim = max_action_dim = 32`: "Shorter state and action vectors will be padded". State is projected linearly into one token | [config.json](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json), [config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py), [paper](https://arxiv.org/abs/2506.01844) |
| Action chunk | `chunk_size = n_action_steps = 50`; 10 flow-matching steps | [config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py) |
| fps assumption | Pretraining standardized to **30 fps** | [blog](https://huggingface.co/blog/smolvla) |
| Language | Tokenized with the SmolVLM2 tokenizer, `tokenizer_max_length = 48`; a newline is appended. Pretraining labels were rewritten by Qwen2.5-VL-3B into short instructions that start with a verb, **under 30 characters** | [processor](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/processor_smolvla.py), [blog](https://huggingface.co/blog/smolvla) |
| Normalization | State and action MEAN_STD, images IDENTITY | [config.json](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json) |
| Defaults | lr 1e-4, cosine decay to 2.5e-6 over 30k steps, warmup 1k; `freeze_vision_encoder = True`, `train_expert_only = True` | [config](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/configuration_smolvla.py) |

### 1.3 Cameras, bimanual, and our stereo head

- **Mapping:** `--rename_map='{"observation.images.<ours>": "observation.images.camera1", ...}'`. It renames observation keys only, and it is required: "Without it, training stops with a feature mismatch error" ([smolvla docs](https://huggingface.co/docs/lerobot/smolvla), [rename map](https://huggingface.co/docs/lerobot/rename_map)).
- **Fewer cameras than three:** `--policy.empty_cameras=N` adds masked dummy images (value -1, attention mask 0) ([rename map](https://huggingface.co/docs/lerobot/rename_map)).
  - From the code: missing camera slots are simply skipped unless `empty_cameras` asks to fill them. The visual-feature consistency check is skipped whenever a rename map is passed ([modeling](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py), [factory.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/factory.py)).
  - So two head images mapped to `camera1` and `camera3` will run. (Inference from the code; not run.)
- **12-dim bimanual: supported by padding.** When fine-tuning from `--policy.path`, output features are taken from the dataset (12-dim action). The model pads to 32 and computes the loss only on the real 12 dims ([factory.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/factory.py), [modeling](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py)).
  - **Inference:** the base was trained on 6-dim data, so the projection weights for dims 7–12 start with little useful prior. The second arm is learned almost from scratch.
  - Some pretraining datasets are named like bimanual sets (for example `so100_bi_hello`, `so100_2Arm3cameras_movebox`; [paper appendix](https://arxiv.org/html/2506.01844)). How those were mapped into the 6-dim base is unverified.
- **Stereo head-only is the least supported part of our setup:**
  - A maintainer warned against two similar views. The recommended setup is a top view plus a gripper camera ([issue #1239](https://github.com/huggingface/lerobot/issues/1239)).
  - The paper slots are top / wrist / side ([blog](https://huggingface.co/blog/smolvla)).
  - A user who asked whether camera names and order matter got no official answer ([issue #1763](https://github.com/huggingface/lerobot/issues/1763)).
  - **Inference:**
    - The two eyes give the policy almost the same 64 tokens twice.
    - A 640×480 image becomes 512×384 inside the padded 512 frame, so a 90° wide view leaves the towel corners small.
    - Without a wrist camera, the slot where pretraining saw grasp close-ups (`camera2`) stays empty or holds an unrelated view.

### 1.4 Training command

Adapted from the [SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla), with the schedule advice from the [HW guide](https://huggingface.co/docs/lerobot/hardware_guide):

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=${HF_USER}/towel_fold_sim \
  --policy.repo_id=${HF_USER}/smolvla_towel \
  --rename_map='{"observation.images.head_left": "observation.images.camera1", "observation.images.wrist_left": "observation.images.camera2", "observation.images.wrist_right": "observation.images.camera3"}' \
  --batch_size=16 --accelerator.gradient_accumulation.steps=4 \
  --steps=20000 --policy.scheduler_decay_steps=20000 \
  --dataset.image_transforms.enable=true \
  --policy.device=cuda --accelerator.mixed_precision=bf16 \
  --output_dir=outputs/train/smolvla_towel --job_name=smolvla_towel \
  --trackio.enable=true
```

- **Gradient accumulation:** the flag shown is the one the NAT VLA docs use ([nat_vla](https://huggingface.co/docs/lerobot/nat_vla)). That it works the same way for SmolVLA is unverified.
- **Shortened schedule:** "If you shorten training… also shorten the LR schedule with `--policy.scheduler_decay_steps≈--steps`" ([HW guide](https://huggingface.co/docs/lerobot/hardware_guide)).
- **T4:** use `--accelerator.mixed_precision=fp16`, since bf16 needs Ampere or newer ([accelerators](https://huggingface.co/docs/lerobot/torch_accelerators)).
- **LoRA:** `--peft.method_type=LORA` targets the expert's q/v projections plus the state and action projections, with a learning rate about 10× higher ([PEFT](https://huggingface.co/docs/lerobot/peft_training)).

### 1.5 Steps, time, VRAM, Colab

| Item | Value | Source |
|---|---|---|
| VRAM | About 10–16 GB at batch 8 with AdamW. Starter GPUs: RTX 4080+, L4, A10G. To reduce it, lower the batch or keep `freeze_vision_encoder=True` | [HW guide](https://huggingface.co/docs/lerobot/hardware_guide) |
| T4 (16 GB) | HF Jobs lists `t4-small`/`t4-medium` as "T4, ACT only". No bf16. **Fits at a small batch: unverified** | [HW guide](https://huggingface.co/docs/lerobot/hardware_guide), [accelerators](https://huggingface.co/docs/lerobot/torch_accelerators) |
| L4 (24 GB) | 5 epochs on about 45k frames, batch 4: **~3–6 h** | [HW guide](https://huggingface.co/docs/lerobot/hardware_guide) |
| A100 40 GB | Same workload at batch 16: ~1–2 h. 20k steps at batch 64: ~4 h | [HW guide](https://huggingface.co/docs/lerobot/hardware_guide), [smolvla docs](https://huggingface.co/docs/lerobot/smolvla) |
| Steps | Docs: 20k as a start. Paper fine-tunes used 100k (sim) and 200k (real) steps. A collaborator said 20k is "likely too low" for 100 episodes with 3 cameras | [smolvla docs](https://huggingface.co/docs/lerobot/smolvla), [paper](https://arxiv.org/abs/2506.01844), [issue #1239](https://github.com/huggingface/lerobot/issues/1239) |
| Colab unit burn | Measured March 2026: T4 1.19, **L4 1.71**, A100 40 GB 5.40 units/h. **Secondary source, unverified**; Google publishes no consumer rates | [McCormick](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) |

**Budget (inference from the rates above):** 200 units ≈ 117 L4-hours or ≈ 37 A100-hours a month. One SmolVLA run of about 20k steps at an effective batch of 64 is roughly 7–15 units on an L4 or about 22 on an A100. So several SmolVLA runs a month are affordable. One X-VLA or π0.5 run on an A100 costs a large share of the month.

### 1.6 Inference speed and asynchronous execution

| Hardware | Runtime | SmolVLA latency | Source |
|---|---|---|---|
| i9-14900HX CPU, 8 threads | vla.cpp | **2,141 ms per chunk**; 2,164 ms round trip, 7.1 Hz control on a UR10e, 12/20 success | [arXiv 2606.08094](https://arxiv.org/abs/2606.08094) |
| Ryzen 7 6850HS CPU | vla.cpp | 3,653 ms round trip, 5.0 Hz, 14/20 success | same |
| Intel Arc integrated GPU | vla.cpp + OpenVINO | **391.6 ms P90** (44.8 ms of that is vision) | same |
| Intel Arc A380 (discrete) | vla.cpp SYCL | 630 ms (host CPU: 1,920 ms) | same |
| RTX 3060 | vla.cpp | 98.9 ms P90 | same |
| RTX 4090 | PyTorch eager / `torch.compile` | 194–207 ms / 40–49 ms per chunk | [issue #4633](https://github.com/huggingface/lerobot/issues/4633) (open PR) |
| RTX 2060 6 GB | PyTorch+AMP / ONNX | 1,181 ms / 601 ms p99. ONNX export changed closed-loop success | [arXiv 2609.14146](https://arxiv.org/abs/2609.14146) |
| Intel Iris Xe (our laptop) | — | **No measurement found** | — |

- **Asynchronous options in v0.7:** these replace the old `async_inference` ([v0.7.0](https://github.com/huggingface/lerobot/releases/tag/v0.7.0)).
  - **Local RTC** (`--inference.type=rtc`) runs inference in a background thread on the same machine ([remote inference](https://huggingface.co/docs/lerobot/remote_inference), [RTC](https://huggingface.co/docs/lerobot/rtc)).
  - **Remote inference** (`lerobot-policy-server` plus `--inference.type=remote`) keeps the robot playing its action buffer while a GPU server computes the next chunk. SmolVLA, ACT and X-VLA have run on real robots this way ([remote inference](https://huggingface.co/docs/lerobot/remote_inference)).
  - **Interpolation:** `--interpolation_multiplier=N` sends N robot commands per policy action ([inference](https://huggingface.co/docs/lerobot/inference)).
- **Paper result for async:** 30% faster task completion (9.7 s vs 13.75 s) with similar success on average. Sorting dropped from 70% to 50% ([paper](https://arxiv.org/abs/2506.01844)).
- **Inference: the arithmetic for our laptop.**
  - At 30 fps a 50-step chunk lasts 1.67 s. CPU latency of about 2.1 s or more is longer than that, so even async playback starves.
  - At 10 Hz a chunk lasts 5 s, so CPU latency fits, but the robot acts on observations 2–3 s old.
  - The Iris Xe via XPU or OpenVINO is the realistic route on the laptop. Measure it first (Open question 1).

### 1.7 Known pitfalls from GitHub issues

- **SmolVLA fails where ACT works, on small or messy datasets** ([#1239](https://github.com/huggingface/lerobot/issues/1239)). Reported fixes:
  - 80 episodes instead of 50.
  - Repeat each variation several times.
  - Smooth, longer demos (fast ~300-frame demos at 30 fps hurt).
  - Drop bad episodes.
  - Fixed cameras.
  - A full-scene view plus a gripper camera.

  The thread also has this collaborator quote: SmolVLA "requires higher quality data compared to ACT".
- **A 0% sim success despite a converged loss** was not resolved in the thread. A maintainer advised debugging with ACT first ([#2259](https://github.com/huggingface/lerobot/issues/2259)). The feature mismatch in that issue came from a stale dataset cache.
- **Camera order and naming** have no official guidance ([#1763](https://github.com/huggingface/lerobot/issues/1763)).
- **Slow eager inference:** a `DynamicCache` crop stops `torch.compile` from working; compiling gave 4–5× in an open PR ([#4633](https://github.com/huggingface/lerobot/issues/4633)).
- **Faster exports can change closed-loop behaviour.** ONNX "FP16/INT8" artifacts were found to be FP32 graphs, and LIBERO-Spatial success fell to about 40% ([arXiv 2609.14146](https://arxiv.org/abs/2609.14146)).
- **At rollout, use the same `--task` string, camera names and resolution as in the dataset,** and the same `--rename_map` as in training ([smolvla docs](https://huggingface.co/docs/lerobot/smolvla)).

### 1.8 What the pretraining data looked like

- **Size:** 481–487 curated community datasets, mostly **SO-100**. Fewer than 30k episodes (about 22.9k) and about 10M frames ([paper](https://arxiv.org/abs/2506.01844), [blog](https://huggingface.co/blog/smolvla)).
- **SO-101:** evaluated in the paper, not pretrained on ([paper](https://arxiv.org/abs/2506.01844)).
- **Rate:** standardized to 30 fps ([blog](https://huggingface.co/blog/smolvla)).
- **Cameras:** views were mapped by hand to top / wrist / other ([blog](https://huggingface.co/blog/smolvla)). The dataset names suggest very mixed rigs ([paper appendix](https://arxiv.org/html/2506.01844)).
- **Compute:** about 30k GPU-hours in total; 200k steps at global batch 256 ([paper](https://arxiv.org/abs/2506.01844)).
- **Results:**
  - SO-100 real tasks: SmolVLA 78.3%, π0 61.7%, ACT 48.3%.
  - SO-101 Lego pick-place: 90% in distribution, 50% out of distribution (ACT: 70% / 40%) ([paper](https://arxiv.org/abs/2506.01844)).

## 2. Open robot foundation models (December 2026)

### 2.1 Comparison of the main candidates

Release date is the first public weights or tag. Params come from the safetensors totals on each Hugging Face model page.

| Model | Released / license | Params | Fine-tune VRAM | Inference VRAM | LeRobot native | Pretrained on SO-100/101? | Bimanual | Cloth / folding results |
|---|---|---|---|---|---|---|---|---|
| **SmolVLA** | 2025-06 ([card](https://huggingface.co/lerobot/smolvla_base)); Apache-2.0 | 0.45B | ~10–16 GB at batch 8 ([HW guide](https://huggingface.co/docs/lerobot/hardware_guide)) | CPU possible (§1.6) | Yes | **Yes, SO-100** | Padding only | Sim LeHome garments, 40% ([team write-up](https://cwoodhayes.github.io/projects/lehome-challenge-2026/), not official) |
| **π0** | openpi 2025; weights tagged `gemma` license on HF ([pi0_base](https://huggingface.co/lerobot/pi0_base)) | 3.5B | LoRA >22.5 GB, full >70 GB ([openpi](https://github.com/Physical-Intelligence/openpi)) | >8 GB | Yes (`pi0`) | No (UR5e, Franka, Trossen, ARX… [docs](https://huggingface.co/docs/lerobot/pi0)) | Yes | Yes (landscape doc) |
| **π0.5** | 2025-09 ([openpi](https://github.com/Physical-Intelligence/openpi)); `gemma` license on HF ([pi05_base](https://huggingface.co/lerobot/pi05_base)) | 3.6B | Same as π0. LeRobot recipe "sized for a single 80 GB GPU"; LoRA supported ([pi05](https://huggingface.co/docs/lerobot/pi05), [PEFT](https://huggingface.co/docs/lerobot/peft_training)) | >8 GB | Yes (`pi05`) | No | Yes | Basis of the **LeHome winner** (sim 1st, real 2nd), with RL on top ([arXiv 2606.27163](https://arxiv.org/abs/2606.27163)) |
| **π0.6 / π0.7** | **No open weights.** openpi news stops at Sept 2025. An issue asking for π0.6 is open. Existing "pi0.6" repos are third-party ([openpi](https://github.com/Physical-Intelligence/openpi), [issue #791](https://github.com/Physical-Intelligence/openpi/issues/791)) | — | — | — | — | — | — | — |
| **GR00T N1.7** | Tag 2026-04-18 ([releases](https://github.com/NVIDIA/Isaac-GR00T/releases)); code Apache-2.0, weights NVIDIA Open Model License | 3.1B | ≥40 GB recommended ([repo](https://github.com/NVIDIA/Isaac-GR00T)) | ≥16 GB | Yes (`groot`, N1.7 only; N1.5 removed) ([docs](https://huggingface.co/docs/lerobot/groot)) | No. SO-100 is only a 5-episode `NEW_EMBODIMENT` fine-tune example | Yes (pretraining includes bimanual) | None stated. Relative end-effector actions; **20k h of egocentric human video** in pretraining ([repo](https://github.com/NVIDIA/Isaac-GR00T)) |
| **X-VLA-0.9B** | arXiv 2025-10-11; LeRobot weights 2025-11 ([arXiv](https://arxiv.org/abs/2510.10274), [xvla-base](https://huggingface.co/lerobot/xvla-base)); Apache-2.0 | 0.88B | "Large VLA" group, 24–40 GB at batch 8 ([HW guide](https://huggingface.co/docs/lerobot/hardware_guide)). LoRA code released upstream ([repo](https://github.com/2toinf/X-VLA)) | Not stated. Upstream inference runs on **Intel XPU** (tested on an Arc Pro B60) ([repo](https://github.com/2toinf/X-VLA)) | Yes (`xvla`), with **`so101_bimanual` action mode** (12 real dims → 20 model dims) ([docs](https://huggingface.co/docs/lerobot/xvla)) | No (DROID, RoboMind, AgiBot; 290k episodes) | Yes | **Best open folding result:** about 100% success, 33 folds/h on a bimanual Agilex after 1,200 demos ([arXiv html](https://arxiv.org/html/2510.10274v1)); [`lerobot/xvla-folding`](https://huggingface.co/lerobot/xvla-folding) checkpoint |
| **OpenVLA-OFT** | 2025-02 ([arXiv 2502.19645](https://arxiv.org/abs/2502.19645)); MIT ([card](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial)) | 7.5B | 27–80 GB ([repo](https://github.com/moojink/openvla-oft)) | 16–18 GB | No | No | Yes (ALOHA) | Shirt and shorts folding on ALOHA (landscape doc) |
| **RDT2 (VQ / FM)** | Weights 2025-09, paper 2026-02 ([repo](https://github.com/thu-ml/RDT2), [arXiv 2602.03310](https://arxiv.org/abs/2602.03310)); Apache-2.0 | 7B Qwen2.5-VL + 400M action expert | FM expert ~16 GB; VQ LoRA >32 GB; full >80 GB | ~16 GB, >32 GB RAM | No (Ubuntu 24.04 only) | No. UMI human data; zero-shot needs the designated gripper and **wrist cameras** | Yes (UR5e, FR3) | No. Zero-shot is limited to "simple" tasks like pick, place, wipe |

### 2.2 2026 releases with SO-101 checkpoints

All of these are in LeRobot.

| Model | Released | Params / license | SO-101 checkpoint | Notes for us |
|---|---|---|---|---|
| **OpenGalaxea G0.5** | 2026-07 ([g05_so101](https://huggingface.co/lerobot/g05_so101)) | 2.9B / G0.5 Community License | `lerobot/g05_so101`: single right arm, exterior plus optional wrist cameras, 30 fps ([docs](https://huggingface.co/docs/lerobot/g05)) | Single arm; custom license; VRAM not stated |
| **FLUX 3 Action** | 2026-09 ([card](https://huggingface.co/black-forest-labs/flux-3-action-so101)) | 6.9B / other, gated | `flux-3-action-so101`: scene and wrist cameras, **30 Hz**, LoRA in LeRobot ([docs](https://huggingface.co/docs/lerobot/flux3)) | Too big for Colab or the laptop (inference); needs NATTEN wheels |
| **MolmoAct2** | 2026-06 ([card](https://huggingface.co/lerobot/MolmoAct2-SO100_101-LeRobot)) | 5.4B / Apache-2.0 | `MolmoAct2-SO100_101-LeRobot`, two cameras ([docs](https://huggingface.co/docs/lerobot/molmoact2)) | Needs an NVIDIA GPU. A community `molmoact2_fold_tea_towel_20k` exists; no metrics seen |
| **Praxis-1** (Runway) | 2026-11 ([card](https://huggingface.co/runwayml/praxis-1-so101)) | 27B MoE (~3B active) / Apache-2.0 | `praxis-1-so101`, joint space ([docs](https://huggingface.co/docs/lerobot/praxis)) | Inference needs an **80 GB GPU**. Out of scope |
| **NAT VLA** | 2026-11 ([card](https://huggingface.co/ahad-j/nat-vla-450m)) | 0.54B / LFM Open License (free under $10M revenue) | No; the docs show an SO-100 deployment of a user fine-tune ([docs](https://huggingface.co/docs/lerobot/nat_vla)) | Same size class as SmolVLA; streams tokens. Pretraining mix and cloth results unverified |

### 2.3 Policies LeRobot supports (v0.7.1)

The list comes from [`src/lerobot/policies`](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies) and the [docs table of contents](https://github.com/huggingface/lerobot/blob/main/docs/source/_toctree.yml). Notes come from each policy's page at `huggingface.co/docs/lerobot/<name>`.

| Policy | One-line note |
|---|---|
| `act` | Action-chunking transformer trained from scratch; ~2–6 GB; our baseline |
| `diffusion` | Diffusion Policy from scratch; ~8–14 GB |
| `vqbet`, `tdmpc` | Light behaviour cloning / model-based RL baselines (~2–6 GB group) |
| `gaussian_actor` | Actor for LeRobot's RL (HIL-SERL) actor–learner stack (unverified beyond the source file) |
| `multi_task_dit` | ~450M CLIP + diffusion-transformer policy, language-conditioned, no VLA pretraining |
| `smolvla` | 450M VLA pretrained on SO-100 community data |
| `pi0`, `pi0_fast`, `pi05` | Physical Intelligence ports (3.5–3.6B); π0.5 needs q01/q99 stats |
| `fineart_vla` | π0.5 variant with a trainable language head for subtasks and memory (Apache-2.0) |
| `groot` | GR00T N1.7 3B (N1.5 removed) |
| `xvla` | X-VLA 0.9B, soft prompts per embodiment, `so101_bimanual` mode |
| `wall_x`, `wall_oss_05` | XSquare WALL-OSS and Wall-OSS-0.5 (4B, 26-dim canonical actions) |
| `eo1` | EO-1, Qwen2.5-VL-3B with a flow-matching head (MIT weights) |
| `evo1` | InternVL3-1B backbone with a flow-matching head (~0.78B LIBERO checkpoint) |
| `dm05` | Dexmal DM0.5 (5.2B, `gemma` license) |
| `g05` | OpenGalaxea G0.5, Qwen3.5-2B, optional chain of thought; has an SO-101 checkpoint |
| `molmoact2` | AllenAI MolmoAct2 (5.4B); has an SO-100/101 checkpoint |
| `nat_vla` | 450M LFM2-VL with neural action tokens and streaming |
| `lingbot_vla_v2` | Robbyant 6B, 55-dim canonical space, mixture-of-experts action expert; 96 GB-class training |
| `vla_jepa` | Qwen3-VL-2B plus a V-JEPA2 world-model auxiliary loss |
| `lawam`, `fastwam`, `longwam`, `lingbot_va`, `cosmos3`, `flux3`, `praxis` | World-action models built on video diffusion (Wan2.2, Cosmos 3, FLUX); 5B–27B; 18–80 GB GPUs |

## 3. Recommendation

### 3.1 Order

1. **ACT, single strategy (B), as planned.** It is the cheapest debugging baseline. A maintainer recommends it before a VLA ([#2259](https://github.com/huggingface/lerobot/issues/2259)). It runs on a T4 ([HW guide](https://huggingface.co/docs/lerobot/hardware_guide)), and it is the only model that will clearly run in real time on the laptop CPU (inference).
2. **SmolVLA, mixed strategies, with the §3.2 setup.**
   - It has the best evidence on exactly our robot and task family (LeHome, [write-up](https://cwoodhayes.github.io/projects/lehome-challenge-2026/)).
   - It trains on an L4 within the budget.
   - It is the only VLA with any measured CPU or iGPU latency (§1.6).
3. **X-VLA instead of π0.5 as the third model.**
   - It has native `so101_bimanual` support and the strongest open folding result.
   - It is Apache-licensed, with no gated Gemma tokenizer.
   - It has upstream Intel-GPU inference.
   - Cost: it is in the 24–40 GB training class, so plan on an A100 session (about 5.4 units/h) or LoRA. Its laptop inference speed is unverified and likely about 2× SmolVLA's (inference from 0.88B vs 0.45B params).
4. **π0.5 LoRA only after buying an NVIDIA GPU, or with Colab-hosted remote inference.** It produced the best LeHome result, but that also took RL and DAgger ([arXiv 2606.27163](https://arxiv.org/abs/2606.27163)). Its >8 GB inference requirement rules out the laptop ([openpi](https://github.com/Physical-Intelligence/openpi)).

**Not recommended now:**
- **GR00T N1.7:** ≥40 GB fine-tune, ≥16 GB inference, and relative end-effector actions that need IK for a 5-DoF arm. Its egocentric human-video pretraining is relevant to [0004](../decisions/0004-perception.md)'s EgoMimic option later.
- **OpenVLA-OFT, RDT2:** not in LeRobot, 7B class, Linux-only. RDT2 also assumes UMI wrist cameras.
- **World-action models:** 18–80 GB.

### 3.2 Setup changes that make SmolVLA (and X-VLA) work best

| Change | Why | Trade-off |
|---|---|---|
| **Record at 30 fps** (sim and real) | Matches SmolVLA pretraining (30 fps) and the LeHome sim set. With 50-step chunks, 10 Hz means 5 s open-loop chunks; FLUX 3 SO-101 also uses 30 Hz ([blog](https://huggingface.co/blog/smolvla), [LeHome sim](https://huggingface.co/datasets/lehome/dataset_challenge_merged), [flux3](https://huggingface.co/docs/lerobot/flux3)) | The scripted trajectories are interpolated, so 30 Hz actions cost nothing. **Rendering two or three views costs 3× per demo** on the laptop ([0004](../decisions/0004-perception.md) already flags rendering as the slowest part). Fallback: keep 10 Hz and set `n_action_steps≈10–15` (inference) |
| **Add two wrist cameras** (left `camera2`; right in `camera3` or by dropping one eye) | Pretraining slot 2 is a wrist view. The maintainer recommends top plus gripper and warns against two similar views. Both LeHome datasets, FLUX 3 and G0.5 SO-101 use wrist cameras ([#1239](https://github.com/huggingface/lerobot/issues/1239), [LeHome real](https://huggingface.co/datasets/lehome/dataset_challenge_real)) | About $10–30 for two USB cameras (unverified). It departs from the human-like head goal, but it is exactly [0004](../decisions/0004-perception.md)'s setup A baseline. **Run setup A against B2 with SmolVLA in sim** |
| **Head: feed the left eye only, as `camera1`** | Avoids duplicate tokens; `camera1` was the top / scene view in pretraining | Loses stereo depth cues; B2 (both eyes) stays as an ablation |
| **640×480 capture** | SmolVLA pads to 512 on the long side, so storing more than about 512 px brings no gain; much less loses towel-corner detail ([modeling](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py)) | None |
| **`bi_so_follower` keys and units in sim**; absolute joint-position actions | Sim and real datasets merge, and LeHome data can be added without remapping (LeHome's joint conventions are unverified) | Units must match the real calibration |
| **Strategy in the prompt**, short verb phrases: "fold towel by pushing" / "fold towel by pulling" | Matches the pretraining label style (under 30 characters, starts with a verb, [blog](https://huggingface.co/blog/smolvla)). Makes the push/pull choice explicit instead of relying on flow matching alone to keep the modes apart | Inference: changes [0003](../decisions/0003-continuous-control-policy.md)'s assumption. You can still train one model on both, then test with a neutral prompt |
| **Bimanual from the start** (not single-arm) | A towel needs two arms. Padding supports 12 dims; X-VLA has a dedicated mode | Arm 2 gets little prior from SmolVLA (§1.3) |
| **Co-train or pre-fine-tune on LeHome sim data** (1,000 bimanual SO-101 garment episodes, 30 fps) | The only large public bimanual SO-101 cloth set ([dataset](https://huggingface.co/datasets/lehome/dataset_challenge_merged)) | Isaac Sim visuals, different cameras and garments. Value unverified |
| **Visual augmentation on** | Rendered images to real cameras; LeHome teams used colour jitter and blur ([write-up](https://kjyothiswaroop.github.io/project/lehome-challenge/)) | Slightly slower data loading |

### 3.3 What this contradicts in the current plan

- **10 Hz recording:** move to 30 Hz, or accept a weaker SmolVLA prior and stale 5 s chunks.
- **Stereo head only:** SmolVLA's pretraining benefit assumes a scene view plus a wrist view. Head-only should become an ablation, not the default for the VLA stage.
- **π0.5 as step 3:** it cannot run on the laptop. X-VLA is the better-fitting third model; keep π0.5 for after a GPU purchase.
- **"SmolVLA because it is pretrained on SO-101":** it is pretrained on **SO-100**, not SO-101, and single-arm ([paper](https://arxiv.org/abs/2506.01844)). [0003](../decisions/0003-continuous-control-policy.md) says "SO-100/101". The difference is small for joint kinematics, but the claim should be corrected.

## Open questions

1. How fast is SmolVLA on the Iris Xe? Measure `--policy.device=xpu` (PyTorch XPU) and OpenVINO, and run ACT on the CPU for comparison. No published number exists. This decides between local RTC and needing a GPU or remote server.
2. Can a Colab GPU host `lerobot-policy-server` for the real robot? It would need a reachable Zenoh router ([remote inference](https://huggingface.co/docs/lerobot/remote_inference)). Latency over the internet and Colab's terms of use are unverified.
3. Does SmolVLA fit a Colab T4 at batch 4–8 with fp16? The docs only say "ACT only" for T4 jobs.
4. How much does LeHome sim co-training help on our MuJoCo towel, given different cameras and simulator? What joint conventions and units does LeHome use?
5. How much X-VLA fine-tuning VRAM does LoRA need through LeRobot, and does its `domain_id` choice matter for a new robot (the docs suggest picking the closest)?
6. Does the left eye alone, both eyes, or the left eye plus wrists win in sim with SmolVLA? (This is [0004](../decisions/0004-perception.md)'s comparison, now with a VLA.)
7. Is the extra rendering cost of 30 fps affordable at ~0.15× real time? Or is 15 fps a usable middle ground? No source tests 15 fps with SmolVLA.
8. Are any official numbers available for SmolVLA, X-VLA or π0.5 on the LeHome benchmark? The official site returned 404, and team pages report only their own results.
