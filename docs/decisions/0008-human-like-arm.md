# 0008: A custom human-like arm replaces the SO-101; its spec is frozen for simulation

**Status:** accepted, 2026-12-25. Replaces the robot part of [0006](0006-robot-and-compute.md); compute is unchanged.

## Decision

Two custom arms hang from a shoulder bar on a column, with the stereo head on top. Each arm has 6 joints in a
person's order plus a parallel gripper. The policy is expected to fold within the arm's reach (fold in half from the
middle, rotate or drag the garment). The arm doesn't need to reach every corner of a large garment.

**Arm spec v1 (frozen):** the simulation and all training data use exactly this:

| | value |
|---|---|
| shoulders | 55 cm above the table, 40 cm apart, 3 cm over the table (front edge moved 5 cm under them on 2026-12-25, so a shifted or rotated 40 cm towel stays on the table) |
| links | 30 cm j1 axis to elbow axis, 30 cm elbow axis to wrist-bend axis, about 9 cm wrist-roll horn face to fingertip |
| j1 shoulder forward/back | -40 to +150 deg, NEMA17, 15:1 (two belt stages) |
| j2 shoulder sideways | -10 to +90 deg, NEMA17, 15:1 |
| j3 upper-arm twist | -70 to +70 deg, STS3215 |
| j4 elbow | 0 to +145 deg, STS3215, 2:1 belt |
| j5 wrist bend | -110 to +80 deg, STS3215 (v1.1, was -80 to +80) |
| j6 wrist roll | -90 to +90 deg, STS3215 |
| gripper | parallel, 0 to 8 cm span, STS3215 (reports load) |

The geometry and masses are in `spike/arm_design.py` (`spike/models/arm_design.xml`).

## Why

- On a 60x60 cm garment the SO-101 on a riser reaches about half the cloth and misses the middle of the fold line.
  The custom arm reaches the whole fold line with 32 cm of lift (journal 2026-12-25).
- v1.1 (2026-12-25): the detailed model (15.5 cm hand) lifted only 18 cm at the fold line with the wrist at
  -80 to +80 deg; the layout model behind the 32 cm had a 12 cm hand. The wrist was the limit: bending 110 deg one
  way restores 32 cm with no loss of reach (29 cm forward at table height), so the hand keeps its length. A
  shorter hand trades reach for lift. CAD must give the wrist bracket that clearance.
- A human-like arm makes human-like demonstrations and motions map more directly onto the robot. Its joint ranges
  are realistic, so the policy learns only motions the real arm can make.
- A waist joint was rejected: it would carry about 1.9 kg at 26 cm, about 6 N.m.

## Two tracks in parallel

- **Simulation and training** (main focus) use the frozen spec: simple collision shapes, real joint ranges and motor
  limits. They don't wait for CAD.
- **Detailed design** (CAD) runs while training runs. CAD may change shapes and masses, not the spec. If the spec has
  to change, we regenerate the scripted demonstrations and retrain. That's cheap because they're generated in sim,
  not recorded by hand.

## Costs and risks

- No ready LeRobot driver for steppers: a small controller (ESP32) has to be written. The servos are supported.
- We lose the SO-101 community datasets that SmolVLA was pretrained on. Fine-tuning still works, but with less head
  start.
- Parts estimate about $340 for two arms, before cameras and a teleop leader (not priced in detail).
- The design is checked only for holding torque and collisions, not dynamics or the stiffness of printed parts.
