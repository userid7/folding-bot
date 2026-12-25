# MuJoCo spike: towel, two SO-101 arms, stereo head

Measured 2026-12-12 on the dev laptop (i7-1165G7, Intel Iris Xe, 16 GB RAM), MuJoCo 4.1.0, CPU only.

## Setup

```powershell
py -3.12 -m venv .venv   # LeRobot 0.7.1 does not run on Python 3.14
.\.venv\Scripts\python -m pip install mujoco numpy pillow opencv-python
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie spike/third_party/menagerie
cd spike/third_party/menagerie; git sparse-checkout set robotstudio_so101
# optional, for layout_test.py with ARM=so102 (Robonine SO-ARM102, commit 1e17154):
git clone --depth 1 https://github.com/roboninecom/SO-ARM102 spike/third_party/so102
```

Commands are listed at the top of [towel.py](towel.py) (`speed`, `render`, `grasp`, `view`, `watch`, `stereo`), plus [reach.py](reach.py).

## Scene

- **Arms:** two SO-101 arms at y = ±0.28 m, facing each other.
- **Towel:** 0.30 m square, 50 g, `elastic2d="both"`, timestep 2 ms, discrete integrator.
- **Workstation:** an ironing board (1.2 × 0.36 m top, 0.85 m high). It is padded, so friction is 0.9. One separate stand in front of the board carries both arms on a shoulder bar 0.44 m wide, plus the head mast.
- **Stereo head:** egocentric `ego` by default. Eyes 0.30 m above and 0.12 m in front of the shoulder bar (0.05 m before 2026-12-12, kept as `ego_v0` for dataset `towel_B_v0`), a 90° field of view, a 6.5 cm baseline, and pan/tilt locked. The mast stands 24 cm behind the head so the steep wide lens cannot see it.
- **No wrist camera:** the SO-101's wrist camera mount is deleted from the model (decision 0004). Other presets are in `HEADS`. The render timing above used the earlier top-down `overhead` preset, at 60° FOV.
- **Reach in this layout:** with fingers pointing straight down, the far corners are 12 mm out of reach. Instead of moving the hardware, the demos let the fingers lean up to 30° (user decision). The policy learns this from the demos.
- **Rest pose:** the first rest pose pushed the forearm into the board and into the arm's own shoulder, and the arms stayed stuck. The current `HOME` was found by a grid search that rejects any pose with contacts.

## Results

| Check | Result | Verdict |
|---|---|---|
| Speed: 100 / 225 / 400 vertices, passive contact | 2.2× / 1.1× / 0.6× real time | ✅ 225 vertices is usable |
| Speed: same, standard contact | 1.6× / 0.65× / 0.28× real time | Passive contact is about 2× faster |
| Stability | No NaN or penetration in any run (12 speed runs, 60 grasp runs) | ✅ so far. The 100-run randomized check is not done yet |
| Stereo render, 320×240 per eye | 115 ms per pair (~9 Hz) with shadows off; 337 ms with shadows on | ⚠️ 10 Hz recording means ~0.45× real time overall. 500 × 10 s demos ≈ 3 h |
| Reach, fingertip within 25° of straight down | p50 0.185 m, p95 0.338 m, max 0.39 m from the base | ⚠️ Fine for the 0.3 m towel. Marginal for an adult T-shirt |
| Friction grasp, first layout (arms facing each other), passive contact | Crest points lifted: 4 of 5 at friction 2.5, 3 of 5 at 1.5, 2 of 5 at 0.8 | ⚠️ See caveats |
| Friction grasp, ironing-board layout, passive contact | Crest points lifted: 3 of 5 at friction 0.8, 4 of 5 at 1.5, 2 of 5 at 2.5 | ⚠️ Not monotonic in friction: with 5 trials, geometry luck dominates. Needs about 50 trials |
| Friction grasp, standard contact (both layouts) | 2 of 5 at every friction value | ❌ Passive contact is needed |
| Reach, ironing-board layout | All 4 towel corners reachable if the fingers may lean up to 30° (the far corners need about 20°) | ✅ IK prefers fingers straight down, then relaxes the tilt |

## Scripted half-fold ([fold.py](fold.py))

Both arms pinch the near-edge crest (a ridge shortcut under the near edge), lift, carry and lay it on the far edge. The expert reads true vertex positions. Every waypoint is IK-checked before anything moves.

**Success** means the near corners end within 3 cm of the far corners and the towel depth is under 18 cm. A depth under 18 cm alone counts as "folded".

10 trials with the towel shifted ±1 cm in x, friction 1.5:

| Outcome | Trials | Cause |
|---|---|---|
| Folded in half (depth 15–17 cm), corners 4.9–8.4 cm off | 5 | Grasp points sit 4 cm inboard of the corners, so the corners hang and land short |
| Grasp missed (grasped point rose < 2 cm) | 2 | Jaws closed beside the crest |
| Lifted but the fold went wrong (corner error 19.6 cm) | 1 | Not yet diagnosed |
| Unreachable "over" waypoint (1.0–1.2× tolerance) | 2 | The far edge is at the reach limit |
| **Strict success** | **0 of 10** | |

### Strategy comparison

The same 10 towel offsets (±1 cm in x) were used for every strategy. Run with `python spike/fold.py compare 10`.

| Strategy | Folded | Corner error when folded | Grasp missed | Unreachable |
|---|---|---|---|---|
| **A** push: near edge onto far edge | 5/10 | 4.9–8.4 cm | 2 (dx −0.9, −1.0) | 2 |
| **B** pull: far edge onto near edge ("toward yourself") | 4/10 | **3.1–4.2 cm** | 3 (dx −0.9, −1.0, +0.2) | 3 (towel shifted away, dx ≥ +0.6) |
| **C** A plus a corner regrasp | 5/10 | 3.9–6.4 cm. The regrasp improved 3 of 4 folds (8.4 → 3.9 cm best) and worsened 1 | same as A | 2 |

No strategy reached strict success (corners within 3 cm).

**What we learned:**

1. **Grasping is the bottleneck, not strategy.** The same towel offsets (dx −0.9, −1.0) miss the grasp in all three strategies. The miss depends on where the towel sits relative to the ridge and the 2.1 cm vertex grid.
2. **"Pull toward yourself" (B) is the most precise**, with corners 3–4 cm off against 5–8 cm for A. But it has no reach margin: a 6 mm shift away from the robot makes the far edge unreachable. A human would step closer or drag the towel first.
3. **A regrasp helps only after a good first fold.** It costs a second pinch on flat-ish cloth, and it once made the fold worse.

### After the grab fix (crest-top targeting, retry on a missed grasp)

Each arm now aims at the highest vertex of the fold, not any raised vertex near the grasp line. A pinch that lifts the cloth less than 1.5 cm counts as a miss: the arm opens, backs off, and retries up to 3 times, nudging ±5 mm. Same 10 towel offsets as above:

| Strategy | Success | Folded | Median corner error | Missed grasp | Unreachable |
|---|---|---|---|---|---|
| **A** push | 0/10 | 7/10 (was 5) | 5.7 cm | 0 (was 2) | 2 |
| **B** pull | **3/10** (was 0) | 4/10 | **2.7 cm** | 1, after 3 tries | **5** (was 3) |
| **C** push + regrasp | 1/10 (1.2 cm) | 7/10 | 4.4 cm | 0 | 2 |

1. **A's misses are gone.** Every A attempt grabbed on the first try.
2. **B is now the precise strategy, and reach is its whole problem.** When B reaches, it folds within 2.5–4 cm. B fails to reach on both sides of the range. With the towel shifted toward the robot (dx −0.9, −1.0), the far edge flops over the ridge, so its crest-top vertex sits 1–1.5 cm farther out. With the towel shifted away (dx ≥ +0.6), the whole edge is too far. Next: "pull the towel closer first".
3. **Retry has not yet saved a trial.** Its only use (B, dx −0.5) missed three times. In a storyboard at a rounded −0.5 cm, the same case grabbed first time. Grasp outcome changes with millimetres of towel position.
4. **A trial 5 (dx +0.8)** grasped and lifted, but ended with 19.6 cm corner error and was not folded. Not yet diagnosed.

**B's reach failures came from the wrist roll, not distance.** Every B target is reachable with the wrist roll at 0. With the moving jaw on the near side (jaw −1), the far-edge waypoints were out of reach. B now tries jaw −1, which grasps more reliably, and falls back to jaw +1, which reaches farther. B alone with jaw +1 reached everything but missed 5 of 10 grasps. With the fallback, B **folded 8/10 (success 3, median corner error 3.4 cm), 0 unreachable, 2 missed after 3 tries**. The retry saved its first trial (dx −1.0, third try).

**50-trial statistic (dataset `towel_B_v0`, 2026-12-13, seed 0, dx uniform ±1 cm, head `ego_v0`):**

- **Overall:** success 13/50 (26%), folded 36/50 (72%), failed 14/50 (all "missed after 3 attempts"). The retry rescued 2 episodes, both to "folded".
- **The towel shifted toward the robot is the weak spot:**

  | dx | n | success | folded or better |
  |---|---|---|---|
  | −1.0…−0.5 cm | 10 | 1 | 1 |
  | −0.5…0 cm | 11 | 1 | 8 |
  | 0…+0.5 cm | 17 | 8 | 16 |
  | +0.5…+1.0 cm | 12 | 3 | 11 |

- **Cost:** 2.75 h for 50 episodes, median 195 s per episode (a failure records 486 frames against 255 for a success), 16,308 frames.
- **Replays match:** replaying trials 0, 1 and 4 with recording on gave the same outcomes as the dataset. Recording does not change the physics.

**Outcomes are chaotic in the towel position.** Storyboards at the same offsets as trials 2 and 3, differing only at the 1e-8 m level, came out differently: trial 2 failed but its storyboard folded on the third try, and trial 3's corner error was 3.1 cm against 5.8 cm. So 10 trials are anecdotes. Use 50+ before trusting a percentage.

Storyboards: `out/story/story2_*.png`.

Bugs found while getting here. Each also matters on real hardware:

- **SO-101 jaws are not interchangeable.** With the moving jaw on the near side, the right arm lost the cloth on every carry. The planner now fixes the moving jaw on the far side.
- **The Menagerie arm includes a wrist-camera mount.** It hit the arm's own shoulder at some wrist rolls. Our build has no wrist camera, so the mount's collision boxes are removed.
- **Reach limits waypoint heights.** With fingers within 30° of down, the arm manages about 8 cm of height near the edge and about 3–4 cm above the far edge. Lift and retreat therefore move up-and-forward and up-and-back.
- **Grasp points are coarse.** The towel grid is 2.1 cm, so grasp targets snap to vertices. The vertex 2 cm from the corner is out of reach from above.

## Demo recorder ([record.py](record.py))

```powershell
.\.venv\Scripts\python -m pip install "lerobot[dataset]==0.7.1" --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python spike\record.py 50 B --name towel_B_v0    # -> spike/out/data/towel_B_v0
```

The recorder writes a LeRobot v3 dataset in the real robot's format (`bi_so_follower`):

- **State and action:** 12 floats, `left_shoulder_pan.pos` … `right_gripper.pos`. Arm joints are in degrees and the gripper runs 0–100, matching LeRobot's SO-101 with `use_degrees=True`. The action is the commanded joint target.
- **Cameras:** `observation.images.left_eye` and `right_eye`, 240×320 RGB, AV1 video at 30 fps.
- **`ee_pose`:** 20 floats, for the human-video track (see [research](../docs/research/human-egocentric-video.md)). Per arm, it holds the gripper-tip position and 6D rotation in the left-eye camera frame, plus the gripper value. This is the frame in which head-mounted video gives hand poses. It has no `observation.` prefix, so LeRobot policies ignore it. It was checked by projecting the tips back onto the image (`out/ee_check.png`) and by a LeRobot write/read round trip.
- **Task text:** "Fold the towel in half." is the same for every strategy, so the policy chooses push or pull itself.
- **Every episode is kept**, failures included. `sim_labels.jsonl` records each episode's strategy, towel offset, seed, attempts, scores, and a progress label (1 success, 0.5 folded, 0.25 lifted, 0 nothing; decision 0007). Filter at training time.
- **The environment reset is not recorded** (the towel dropping onto the ridge). Retries and settling are recorded, so a missed grasp followed by a retry appears in the demos.
- **Joint zero is a calibration item.** Degrees are measured from the MuJoCo model's zero pose. The real arm's zero comes from LeRobot calibration, so measure a per-joint offset on the first real calibration.

**Cost of one 8.5 s episode (255 frames):**

| Step | Time |
|---|---|
| Rendering | ~37 s (510 images at 72 ms each) |
| Physics | ~39 s |
| IK planning | ~20 s |
| Video encoding | ~10 s |

Rendering is bound by geometry: the two arm models have about 700k mesh triangles, and 120×160 costs the same as 240×320. Reflections off took it from 217 to 72 ms per image. Simplifying the arm meshes is the next speed-up.

## Cloth parameters and sim speed (2026-12-13)

**Cloth matters a lot.** `fold.CLOTHS` holds three test cloths: `soft` (the original guess), `thin` and `stiff`.
The last two come from the MuJoCo towel fitted in Blanco-Mulero et al. 2024, "Benchmarking the Sim-to-Real Gap
in Cloth Manipulation" (arXiv 2310.09543). `thin` scales their stiffness by our/their mass per area, because
their fitted mass (4.7 kg) is not physical. `stiff` uses their numbers as-is. Their edge equality and edge damping
could not be carried over: MuJoCo 4.1 refuses them alongside `<elasticity young>`.

`python spike/fold.py sweep 8 B` (fold B, the same 8 towel offsets):

| cloth | success | folded+ | main failure |
|---|---|---|---|
| soft | 5/8 | 5/8 | towel shifted toward the robot: missed 3x |
| thin | 2/8 | 6/8 | misses; corners land 3-4.5 cm apart |
| stiff | 0/8 | 3/8 | missed 5/8: stiff cloth slips out of the jaws |

So the 72% folded in `towel_B_v0` is a property of the guessed cloth. The teacher must pass across this range,
and the real towel must be measured, before re-recording.

**Speed.** One fold is about 5500 steps at about 9.6 ms each, plus IK. Per step: narrow-phase collision 1.8 ms,
constraint solve 1.5 ms, the rest flex and passive work. About 1400 cloth contacts at the end of a fold.
- IK now runs on an arm-only copy of the scene (`fold.ik_model`): 2.5x faster, identical joint targets.
- Contact options (selfcollide auto/bvh/sap/narrow, internal) change nothing. Turning self-collision off
  halves the step time, but a folded cloth needs it.
- A 4 ms timestep is about 2x faster but blew up in 4 of 16 folds (0 of 16 at 2 ms). Kept at 2 ms.
- The i7-1165G7 has 4 cores and slows under load: 4 parallel folds take about 3x longer each, so only about
  1.3x more throughput. Expect about 60-80 folds per hour on this laptop.
- MuJoCo Warp 4.1 (GPU MuJoCo, tested on its CPU device) accepts the scene. It needs `nconmax`/`naconmax`
  of 4000 or more (the default of 256 overflows and the towel falls through the board). It matches MuJoCo C
  on settling: 0.09 mm mean vertex difference over 300 steps. It does not match a fold: replaying one
  successful fold's controls gave a 14.6 cm corner error, not folded. Normal MuJoCo replays of the same controls
  with 1e-7 to 1e-5 m towel noise all folded, with errors of 2.4-3.0 cm. So the gap is Warp itself (float32 or its
  "experimental" flex support), not chaos. Not usable for fold RL yet.
- Fold-parameter search (search.py, CEM, 4 generations x 6, 8 towel offsets per candidate) did not help: on 16
  held-out offsets the best candidate scored 0.786, the hand-tuned start 0.800. Its 0.858 on the search offsets
  was overfitting. Keep fold B's hand-tuned values. Use more offsets per candidate in any future search.

## Picking up a flat towel (2026-12-13/14)

Every fold above starts from a towel lying over a ridge, so the jaws have an edge to pinch. A real towel lies flat.
[fingertips.py](fingertips.py) is here (`TIPS=1` makes fold.py use it). The test scripts are scratch, not in the
repo: flatgrab, bumpgrab, scoop_design, tipgrab.

- **The coarse towel cannot test this.** Its vertices are 21 mm apart with a 3 mm contact radius: for contact it
  is a 6 mm thick mat, and pads stop on top of it. Pickup tests use a fine towel instead: 31x31 vertices (1 cm),
  radius 1 mm. About 70 ms per step, about 4x slower. The fold scene keeps the coarse towel.
- On the coarse towel, stock jaws lifted 0 of 80 flat grasps. "Push a bump, then grab" (option A, CEM over 6
  parameters, 32 candidates) held 2 of 45 on re-test, both at the one offset the search used: rejected.
- **Option 2 fingertips** (fingertips.py): two flat 2 mm pads, 16 mm wide and 32 mm long, faces meeting flat at
  the gripper's closed limit. The fixed pad ends in a 0.8 mm lip. Same servo, same joint range, same commands.
  The moving jaw's hinge sits 2 cm to the side, so pointing the fingers straight down makes the moving tip dip
  3.9 mm below the fixed tip mid-swing and hit the board. The IK site is therefore rotated 16.8 deg so the
  hinge-to-pinch line points down: the moving tip then sweeps along the board into the pinch.
- **Fine-towel results** (both arms near the near edge, 2 cm inset, close, lift 5 cm; held = worse arm's cloth
  rise >= 2.5 cm; 5 towel offsets -1..+1 cm, 2 closing directions):

  | pad friction | tip heights | soft | thin | stiff | held |
  |---|---|---|---|---|---|
  | 1.0 | +1, 0, -1 mm | 27/30 | 25/30 | 30/30 | 82/90 |
  | 0.7 | 0 mm | 10/10 | 9/10 | 10/10 | 29/30 |
  | 0.4 | 0 mm | 9/10 | 9/10 | 9/10 | 27/30 |

  Of the 12 misses, 10 were health-check aborts: one cloth vertex (52 mg) pinned between pad and board was pushed
  5-7 mm into the board, a sim artifact. Re-run with only NaN aborting, all 10 held (3.3-5.4 cm). True misses: 2
  of 150. Friction runs set the cloth friction to the same value, because MuJoCo takes the max of a contact
  pair's two frictions.
- **Fold B with the tips fails** (2026-12-14, `TIPS=1 python spike/fold.py sweep 8 B`, coarse towel): folded 1/24,
  almost every trial "missed after 3 attempts". Stock jaws, same day, same offsets: folded 22/24, success 6/24.
  Not yet diagnosed. Prime suspect: the coarse towel's 6 mm contact thickness, which also broke the flat
  pickup test; the tips were only ever validated on the fine towel.
- Caveats: low pad friction doing as well as high probably means the sim pinch traps cloth geometrically, so it
  overstates the real grip; test a printed pad on the real towel before dropping a rubbery face. The pad clip is
  not designed. tipgrab caches the wrist roll per worker, so a re-run can differ from the original run.

## Evaluation plan (trained policies)

1. **Fixed held-out towels:** 50 towel offsets drawn with a seed not used for training. Every policy and the scripted expert run on the same 50.
2. **Same senses as the real robot:** the policy gets only the head cameras and 12 joint values, closed loop at 30 fps, with a time limit of about 25 s.
3. **Score:** the same `score()` and progress levels as the demos. Failures are labelled: missed grasp, drop during carry, timeout, arms stuck, sim unhealthy.
4. **Two sets:**
   - **In-distribution:** the training range of offsets.
   - **Shifted:** bigger offsets, a rotated towel, other friction, other lighting and colours.
5. **Model comparison:** a new model counts only if it beats the previous one on the same towels. With 50 trials the 95% margin is about ±13 points.

## Grasp caveats

- **The towel is not flat when grasped.** A 1.5 cm ridge lifts the edge so the stock jaws can straddle it. Picking up cloth that lies fully flat is still open.
- **Only 5 distinct grasp points were tested.** The 10 target points map onto 5 grid vertices (2.1 cm spacing), so each result appears twice in the raw output.
- **The point that always fails has a 24 mm IK error.** That failure is likely a reach or IK problem, not a friction problem.
- **The best friction value is unrealistically high.** Friction 2.5 gave the best result, but real cotton on 3D-printed PLA is likely well below 1 (unverified). The grasp works by over-gripping.
- **Settings that mattered:**
  - Commanding the gripper fully closed (`-0.17`). The 4 mm tip gap is smaller than the 6 mm cloth thickness.
  - Rolling the wrist so the jaws close across the crest.

## Verdict

**Go for MuJoCo on a coarse towel.** Speed and stability are good enough to generate demos overnight. The risks for the grasp-research phase are realistic friction and flat-cloth pickup.
