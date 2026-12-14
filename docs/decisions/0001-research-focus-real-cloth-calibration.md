# 0001: Research focus is calibrating the sim to real cloth, not porting GarmentLab

**Status:** accepted, 2026-12-12

**Decision:** match the simulator to real cloth, measured with phone video. Do not match it to another simulator. From GarmentLab, take only the parts that work in any simulator: task definitions, garment meshes (after a licence check), and keypoints.

**Why:**
- GarmentLab publishes no numbers on how well its simulation matches real cloth.
- Its physics is PhysX particle cloth, which NVIDIA has since removed.
- Its repo has no licence.

Copying it would make us more like GarmentLab, not more like reality. See [research](../research/mujoco-garment-feasibility.md).

**Consequence:** real cloth data (phone clips) is collected during the simulation-only phase.
