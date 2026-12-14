# 0006: Robot is SO-101 by default, and compute is CPU plus Colab

**Status:** accepted, 2026-12-12

## Robot

**Decision:** SO-101 is the default. Two arms, bought in two phases. A reach check in sim decides before any purchase:
- Can two arms reach every corner of a towel and of an adult T-shirt?
- Can the gripper, with custom fingertips, pinch cloth lying flat?

If the reach check fails, compare a Cartesian gantry model in sim.

**Why:**
- It is the cheapest arm with real support: about $230 per leader/follower set.
- MuJoCo Menagerie already has a model of it.
- LeRobot supports it, including bimanual setups.
- Community towel datasets exist.

**Weaknesses:**
- Reach is about 0.35 m (from the Menagerie link lengths, not measured).
- The arm has 5 joints plus a gripper.
- The stock gripper is not made for flat cloth.
- The hobby servos have backlash.

## Compute

**Decision:**
- Simulate a coarse towel (≤400 vertices) in MuJoCo on the laptop CPU.
- Simulate T-shirts (M2 and later) in Newton on a Colab GPU.
- Train on the 200 Colab compute units a month included with Google AI Pro.

**Why:**
- The laptop has an Intel Iris Xe and no NVIDIA GPU. Measured: a 484-vertex MuJoCo cloth runs at 0.15× real time; a 2,500-vertex cloth at 0.01–0.04×.
- MJX has no flex support, and MuJoCo Warp's flex support is experimental.
- Isaac Sim needs an RTX 4080 or better.

See the [research](../research/mujoco-garment-feasibility.md).
