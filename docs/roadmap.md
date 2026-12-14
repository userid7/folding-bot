# Roadmap

A learning and research project: a cheap robot that folds clothes, trained mostly in simulation. Failing is acceptable as long as we learn why.

**Research question:** how close can a cheap setup (a laptop CPU, Colab, and arms costing about $230 a set) get to FoldNet++-style transfer from simulation to the real world? The bet is that calibrating the simulator against real cloth and modelling grasps can stand in for large compute. FoldNet++ reached >90% on real T-shirts from synthetic data, using 96 RTX 4090s for 7 days ([research](research/mujoco-garment-feasibility.md)).

**Measure:** the calibrated sim plus fewer than 20 real demos matches the success of 50 real demos on the same 10 real trials.

## Stages

Pass bar for each stage: about 60% success over 10 trials.

| Stage | Task | Notes |
|---|---|---|
| M1 | Fold a flat towel in half | Proves the record, train and evaluate loop works |
| M2 | Fold a flat T-shirt | Needs two arms. T-shirt simulation moves to Newton on Colab |
| M3 | Take one crumpled item, flatten it, then fold it | |
| M4 | Fold a pile of laundry | The final goal |

## Phase 1: simulation only, no hardware

There is no time limit. The phase ends when the checklist passes, or when we learn MuJoCo cannot do the job and switch simulators.

1. **Spike** (go/no-go for MuJoCo itself, measured within days): a coarse towel (≤400 vertices), the SO-101 model, and the stereo pan-tilt head. It measures stability, speed, grasping, and whether two arms can reach every towel and T-shirt corner. See [spike/](../spike/).
2. **Grasp research:** make a pinch hold the cloth by friction. If that still fails after about 2 weeks, fall back to a weld plus a grasp-success model ([0005](decisions/0005-grasp-modelling.md)).
3. **Phone-video calibration:** draw dot markers on a real towel, film about 10 clips of lifting, dragging, dropping and hand-folding it, and fit the MuJoCo cloth parameters to them. Check the fit on held-out clips.
4. **Scripted towel half-fold demos**, then train ACT on Colab.
5. **Camera comparison**, only after step 4 works ([0004](decisions/0004-perception.md)).

### Checklist before buying any hardware

All five must pass. The thresholds are first guesses; revise them once we have real numbers.

- [ ] **Stability:** 100 randomized runs with no blow-ups and no cloth passing through itself.
- [ ] **Speed:** at least 500 scripted demos generated overnight, on the laptop or on Colab.
- [ ] **Grasp:** the simulated SO-101 lifts a towel corner in at least 80% of attempts.
- [ ] **Realism:** the calibrated towel matches the real towel's outline in held-out phone clips. Set the IoU threshold during the work.
- [ ] **Task:** the half-fold policy succeeds at least 80% of the time in sim with randomized physics.

## Phase 2: hardware

The budget is under $500. Buy in two phases: one SO-101 set first, and a second set before M2. Source parts and printing in Indonesia (Tokopedia/Shopee), or compare against import costs. A used Kinect v2 is the option if depth wins the camera comparison.
