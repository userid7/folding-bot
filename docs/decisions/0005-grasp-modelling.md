# 0005: Grasp modelling: friction first, then a weld with a success model

**Status:** accepted, 2026-12-12

**Decision:** make the simulated pinch hold the cloth by friction, with no welding:
- tune the contact settings
- try MuJoCo's IPC contact mode
- make the cloth mesh locally denser near the fingers
- give the gripper custom fingertips

This has a time limit of about 2 weeks. If it fails, weld the cloth to the gripper on contact and add a learned grasp-success model, calibrated later from real grasps.

**Why:**
- Grasp failures were the main real-world failure in both SpeedFolding and FlingBot.
- MuJoCo users report cloth slipping out of grippers (GitHub issues #1480 and #1556).
- GarmentLab avoids the problem with a PhysX attachment.
- A continuous policy trained on a weld learns timing that does not exist in reality.

Making friction grasps work would be a contribution in its own right.
