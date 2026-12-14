# 0004: Perception is vision plus joint angles, starting with a fixed head

**Status:** accepted, 2026-12-12

**Decision:**
- **Policy inputs:** camera images plus joint angles. No touch or force sensing. A human teleoperator folds with the same information.
- **The head:** a stereo pair of cameras on a pan-tilt head. Its joints are locked (fixed) at first. The default is the egocentric `ego` pose (changed 2026-12-12 at the user's request):
  - eyes about 30 cm above the shoulder bar and 5 cm in front of it
  - a wide 90° lens, like Aria glasses or a GoPro
  - arms and head on one stand

  **Why:** to keep open the option of training on head-mounted human video (EgoMimic-style co-training). We match the geometry from eyes to hands, not the eye height above the board, because the robot's shoulders sit at board height while a person's are about 45 cm above it.

  **Known gaps to human video:**
  - human hands are not two-jaw grippers
  - human heads move constantly
  - the fixed head differs from a moving one; the planned pan-tilt narrows this

  **Other presets** in `spike/towel.py`: `human` (stand behind the arms), `aligned_high`, and `overhead` (SpeedFolding-style). The camera comparison should measure `ego` against `overhead`. A moving head comes later, and only if the fixed version comes close to the baseline. A camera on a third arm comes only if pan-tilt helps.
- **The comparison:** compare these camera setups in sim, after the towel fold works:

  | Setup | Cameras |
  |---|---|
  | A | Wrist plus top camera (baseline) |
  | B1 | Stereo plus a learned depth model |
  | B2 | Two raw stereo images fed straight to the policy |
  | C | One camera |
  | D | A depth camera with simulated Kinect v2 noise |

- **Buying a camera:** buy whichever setup wins in sim and also passes a quick real check with cheap webcams or a used Kinect v2.

**Update, 2026-12-12: no wrist cameras for now** (user decision). The research ([vla-model-choice](../research/vla-model-choice.md)) recommended two wrist cameras: SmolVLA's pretraining and the LeHome Challenge both use top plus two wrist cameras. The user chose head-only stereo.

**Cost we accept:** less benefit from SmolVLA/LeHome pretraining. The left and right eyes fill the model's camera slots and the wrist slots stay empty (LeRobot `empty_cameras`). Setup A (wrist plus top) remains a sim-only comparison.

**Update, 2026-12-12 (later): wrist camera removed from the model, head moved 7 cm forward** (user decisions).
- **Goal:** head-only, even in the worst case. The SO-101's `camera_mount` body is deleted from both arms in `build()`: camera, mount part, PCB, lens, and collision boxes (12 g). Setup A now needs that body put back first.
- **Head:** `ego` is now 12 cm in front of the shoulders (was 5 cm), still 30 cm up with a 90° lens. The old pose is kept as `ego_v0`, the head of dataset `towel_B_v0`.
- **Evidence** (`spike/out/occlusion.png`, one B success, left eye; visible towel = pixels with arms drawn over pixels with arms hidden):
  - Old vs new head: 94% vs 95% on average, 99% vs 99% during the grasp, 84% vs 89% at the end.
  - Arm occlusion was smaller than the storyboards suggested.
  - Wider arms (±0.28 m) were also tested: the far edge goes out of reach, so they were rejected.
- **Stand:** a steep 90° lens looks about 34° back past vertical, so the mast moved 24 cm behind the head and the arm shelf is deeper to hide the mast's lower part. A real stand must keep the mast out of view in the same way.
- **Open:** corner and grasp-point visibility (not just whole-towel) is unmeasured. The far edge's small size in the image may matter more than occlusion.

**Why:**
- The project wants human-like capability.
- Fixed overhead depth works for folding: SpeedFolding reached 93% with an overhead depth camera.
- Learning where to look makes the problem much harder, so the moving head waits.

**Risks:**
- Simulated stereo has no lens distortion, noise or blur, and matching across plain fabric is hard in the real world. Do not trust a sim win for B until we add those artefacts.
- Rendering two views per step may be the slowest part on the laptop.

**Optional check:** a "human folding from the screen only" test (tongs plus a fixed phone feed), used if a camera setup does surprisingly badly.
