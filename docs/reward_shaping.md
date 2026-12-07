# Reward shaping and task changes: what we changed from the stock velocity task, and why

Written 2026-12-07 from `src/trotter_rl/tasks/velocity_env_cfg.py`, `tasks/mdp.py` and
`robot/trotter_constants.py` (branch `gait-tuning-v13`). Every "why" below comes from the
comments in those files or from measurements made in sessions; where something is a guess,
it says so. Almost all earlier changes were made by watching one checkpoint misbehave and
patching the reward, not by controlled comparisons, so treat them as hypotheses, not facts.

The starting point is mjlab's `make_velocity_env_cfg()`: the recipe used by its G1 robot
(a ~35 kg humanoid, legs ~0.8 m, speeds up to 1 m/s). Trotter has 6 joints, no ankles, no
arms, weighs ~1.2 kg, legs ~0.19 m, and walks at 0.1-0.4 m/s. Many recipe numbers are
sized for the big robot and had to change, and some behaviours that the big robot gets for
free (ankles keeping a foot flat, a hip yaw joint for turning) Trotter does not have.

## 1. How the reward works (and what "tolerance" means)

Each reward term returns a number per robot per step; it is multiplied by its `weight` and
summed. Positive weight = encouraged, negative = discouraged.

Most "match a target" terms use the same shape, `exp(-(error / std)^2)`:

- error = 0 gives 1.0 (full reward); the reward falls toward 0 as the error grows.
- `std` is the **tolerance**: how far off you can be before you lose most of the reward.
  Small std = strict, big std = forgiving. At error = std the term keeps 37%; at 2x std, 2%.

The **pose** term applies this to joint angles: reward = `exp(-mean over the 6 joints of
(joint angle - default angle)^2 / std_joint^2)`. So each joint has its own tolerance
(`std_standing`, `std_walking`, `std_running`, chosen by how fast the command is). Worked
example with the hip-roll tolerance of 0.08 rad (4.6 deg): one hip rolled 10 deg (0.175 rad)
gives (0.175/0.08)^2 = 4.8; averaged over 6 joints that is 0.8; reward = exp(-0.8) = 0.45,
so 55% of that term's reward is gone. Both hips at 10 deg: exp(-1.6) = 0.20. The pose
term's weight is 0.5, so its loss is capped at 0.5 per step.

Two things to keep in mind throughout:
- A tolerance is a blunt tool: it limits the *angle*, not the *reason* for the angle. It
  cannot tell a harmful motion from a necessary one that happens to use the same joint.
- The tracking terms ARE the penalty for not moving. Standing still against a 0.3 m/s
  command loses about 2.2 of ~3.0 per step (computed from the formulas, section 3).

## 2. The hip-roll tolerance, honestly

What it is: in the pose term, `std_walking` for hip roll is 0.08 rad (4.6 deg), against 0.6
for the thigh and 1.0 for the knee. (Standing: 0.05 for every joint.)

Why it was added (config comment): with looser values (thigh 0.3, hip 0.15, knee 0.35),
checkpoint 3350 learned a stiff "broken leg" walk: the hip swung outward 5-9 deg (up to 14)
in every swing, knees almost straight, ~2 cm steps. A proper 5 cm step (thigh -30, knee
-60 deg) cost 0.43 per step, while swinging a straight leg 9 deg outward cost only 0.08. So
the policy took the cheap option. Making the hip tight (outward swing costs 0.24) and the
knee loose (a high step costs 0.13) made lifting with the knee the cheap way.

The problem with it (your question): we never found out *why* the policy wanted the hip
motion, we just made it expensive. Hypotheses, none tested:
- Without ankles, the only joint that can shift the body's weight sideways over the stance
  foot is hip roll. Some side-to-side sway in single support is probably necessary, even
  natural for a biped. A tight hip tolerance can punish that sway too, and a joint-angle
  limit cannot separate "stance leg sways the body" (needed) from "swing leg swings outward
  to clear the floor" (the old bad gait).
- The hip roll axis is tilted ~10 deg from horizontal, so rolling also yaws a little. Turning
  in place and sidestepping have no other joint to use. The tight tolerance applied to
  every command above 0.05 (any sidestep or turn too), working against exactly those.
- Foot clearance may have been cheaper via the hip than the knee because of the leg
  geometry, the foot-height reward, or the foot being kept flat.

What we did on `gait-tuning-v13` (commit `e57bc16`, run `gate_hip`): for commands with a
sideways part or a turn, hip roll uses 0.2 rad (11.5 deg) instead; plain forward/backward
keeps 0.08. This is a patch on a patch. A better fix would target the actual bad behaviour,
for example a penalty on the swing foot's sideways distance from the hip (foot y in the
base frame) instead of limiting the joint angle, which would leave stance sway free.
Not built.

## 3. Everything that differs from the stock task

"Recipe" = mjlab's G1 velocity task. "Evidence" says how we know; "unverified" means a guess
or a patch whose effect was never isolated.

### 3.1 Commands (what the robot is told to do)

| Item | Recipe | Trotter | Why / evidence |
|---|---|---|---|
| Speed ranges | x and y +-1.0, yaw +-0.5; curriculum widens x to -2..3 | vx +-0.4, vy +-0.3, yaw +-1.0 (wider than the recipe), fixed | Scaled to the small robot (microduck's values). Wider ranges (+-0.7/0.4/3.0, sweep 2026-11-22) were mostly out of reach: turning ignored, more falls. Widening mid-run made tracking worse and it never recovered. |
| Heading mode, forward-only robots | on | off | We want plain velocity commands like a joystick. |
| Stand-still robots | 10% | **30%** (branch) | All three 2026-12-06 runs marched in place at a zero command; only 10% ever trained to stand. Result not yet known. |
| Turn-in-place commands | none | 15% of commands are a pure turn, 0.4-1.0 rad/s | Uniform sampling gives a pure turn only ~2% of the time; delay-trained policies never learned to turn (0 rad/s at 0.5 and 1.0 commanded). |
| Command curriculum | raises speed | removed | See above. |

### 3.2 Observations (what the policy sees)

| Item | Why |
|---|---|
| No `base_lin_vel` for the policy (the critic keeps it) | A real IMU cannot measure it, only estimate it badly. |
| No height scan | Flat ground. |
| Delay on gyro, gravity, joint pos and joint vel: lag 0-2 policy steps (0-20 ms on this branch; was 0-1 steps of 20 ms), re-drawn every 5 s | The real state is stale by the servo read, IMU read and Python loop. The right range has never been measured; the `run_policy` log has the servo-bus time per step. |

### 3.3 Randomization and disturbances

| Item | Value | Why |
|---|---|---|
| Foot friction | 0.3-1.2 | Floors differ. |
| Base centre of mass | +-1.5 cm each axis | Real CoM differs from CAD. |
| Link masses | +-5% each link, inertia scaled | Weighed masses are not exact; printed infill varies. |
| BAM servo init | per-robot joint friction | Needed by the servo model. |
| Random pushes | +-0.3 m/s, forward and sideways only, every 3-6 s, from the start | The recipe's +-0.5 m/s plus vertical and rotational pushes every 1-3 s "trains a permanently nervous gait". Earlier ramped pushes halved turning tracking at iteration 3000. |

### 3.4 Rewards

Weights are after our changes; recipe values in brackets.

| Term | Value | What it does / why we changed it | Status |
|---|---|---|---|
| `track_linear_velocity` | +2, std 0.32 m/s [std 0.5] | Match the commanded x/y velocity. 0.5 let a standing robot keep 85% of the reward for a 0.2 m/s command (so checkpoint 650 just stood). 0.1 was too strict (flat reward unless already on target: marched in place). 0.32 is microduck's. | evidence |
| `track_linear_velocity_fine` | +1, std 0.1 (new) | Second, strict kernel so small errors matter: stationary against 0.1 m/s now loses 0.2 + 0.63. Loose term gives direction from far away, strict term the last bit. | evidence |
| `track_angular_velocity` | +2, std 0.71 rad/s [same] | Match yaw rate. The kernel also includes roll/pitch rates, so turning only pays while the body is calm. std 0.25 killed turning; splitting it into yaw + a "calm" term made the policy jitter. | evidence; calm coupling is a suspect for weak turning (unverified) |
| `upright` | +2, std^2 0.05 [+1, 0.2] | Stricter, as in microduck: a 4 deg lean costs ~0.19 per step instead of ~0.05, so the body stays level instead of leaning into a shuffle. | evidence |
| `pose` | +0.5 [+1.0]; stds below | Stay near the default pose. Weight halved because at full weight it paid almost as much as tracking for not moving. | see section 2 |
| `pose` tolerances (rad) | standing: all 0.05. walking: thigh 0.6, hip 0.08, knee 1.0. sideways/turn: hip 0.2 (branch). running: 0.8/0.12/1.2 | Chosen so lifting a foot is cheapest through the knee. Old values (0.3/0.15/0.35) gave the "broken leg" walk. | the hip one is a patch (section 2) |
| `body_ang_vel` | -0.05 | Penalize body spinning/wobbling. | unverified |
| `foot_clearance`, `foot_swing_height` | target 5 cm; swing weight -1.0 [-0.25] | Lift feet to a target height. 5 cm because with the crouched leg a 55 deg knee bend lifts the sole ~5 cm. The recipe's -0.25 made a shuffle nearly free for Trotter. -3 and a 7 cm target made no difference (sweep 2026-11-22). Active only when moving is commanded. | evidence |
| `foot_slip` | recipe | Don't drag feet. | recipe |
| `soft_landing`, `dof_pos_limits` | recipe | Don't stomp; stay inside joint limits. | recipe |
| `self_collisions` | -1, threshold 2 N (new) | Legs hitting each other. The recipe's 10 N threshold is for 30 kg robots. | |
| `air_time` | +3, window 0.125-0.4 s, "grounded" variant, **scaled by progress** (branch) | Pays for each foot that has been in the air 0.125-0.4 s: a reward for real steps (microduck's main gait shaper). Max 0.4 s gave the steadiest gait (0.37 s steps, 2.5 steps/s, 4-5 cm lift; sweep 2026-11-22). The minimum must stay reachable or young policies hop. "Grounded" pays nothing while both feet are airborne (hopping). **Problem found 2026-12-06:** it paid for marching in place as much as for walking, and at the end of `baseline` earned 1.37 per episode against 0.78 for linear tracking. Now multiplied by 0.25 + 0.75 x progress (fraction of the command achieved in its own direction). | the gate is untested in training until `gate` results |
| `foot_flat` | -5 (new) | Penalize a tilted sole in stance: sin^2(tilt) per foot. Without an ankle a foot is only flat when the leg is vertical. Checkpoint 2750 stood knock-kneed on the outer edges of its feet (hip roll ~12 deg inward). | evidence; also restricts hip roll in stance (note in section 2) |
| `knee_bird_bend` | -4, **removed on this branch** | Penalized bending the knee backwards-to-forwards ("bird" way). Needed on the V8 leg; the current leg favours the human way. `nobird` run showed no difference. | was V8-specific |
| `standing_joint_motion` | -0.03 (branch, new) | Sum of squared joint speeds, only at a zero command. Marching at zero command costs 14-19, so 0.4-0.55 per step. | untested until `stand30_still` results |
| `action_rate_l2` | ramp -0.1 -> -0.3 -> -0.6 -> -1.0 at iterations 0/500/1000/1500 [-0.1] | Penalize changing targets abruptly. Policies chattered (~20% of the time at the torque limit), which would cook the servos. Starting strong made fresh policies afraid to move, so it ramps (same as microduck). | evidence |
| `angular_momentum` | removed | Needs a sensor we don't have. | |

### 3.5 Terminations and episode

- 20 s episodes (recipe); `fell_over` at 70 deg tilt (recipe).
- `illegal_contact` (added): anything above the knees touching the floor, 1 N. Lower legs
  are excluded on purpose: their ends are ~6 mm above the soles and the feet tilt in normal
  walking (no ankles), so a shin brushing the floor is not a fall.
- No terrain-edge termination (infinite plane).

### 3.6 Robot and simulation

| Item | Value | Why |
|---|---|---|
| Action scale | 0.5 rad per unit of policy output | Target = default angle + 0.5 x output. Too small: no real steps; too big: violent early exploration. |
| Servo model | BAM STS3215 (m6 parameters), P gain 32 | Fits the real hanging sine logs best (0.3-3.5 deg RMS). Full-torque behaviour is not checked: the hanging test barely loads the servos. |
| Command delay | 3-8 physics steps of 5 ms (15-40 ms) | Measured ~30 ms on the real robot (ESP32 tick, USB, Python loop, servo); may be lower on the Pi. |
| Policy step | 10 ms (decimation 2) on this branch; recipe/main 20 ms | `dec2` experiment. PPO rollout (24 steps) and discount unchanged, so they now span half the time. |
| Model | V13: assembly origin at the base's centre of mass, facing +X | Replaced the old `_reframe_base` code. |
| Foot friction | 1.0 (grippy), randomized 0.3-1.2 | |

## 4. What the experiments have shown so far

All numbers: 16 robots per command, in simulation, achieved velocity at a commanded 0.3 m/s
forward / -0.3 backward / 0.2 sideways / 0.8 rad/s turn. Cluster was unreachable on
2026-12-07 morning; the later runs are below the first table.

| Run | Checkpoint | Forward | Backward | Sideways | Turn +/- |
|---|---|---|---|---|---|
| `baseline` (main, unchanged) | 4750 | 0.12 | -0.03 | ~0.02 | 0.18 / -0.11 |
| `nobird` (no `knee_bird_bend`) | 3950 | 0.13 | -0.07 | 0.01-0.04 | 0.10 / -0.13 |
| `dec2` (10 ms steps) | 6700 | 0.17 | -0.11 | 0.03-0.05 | 0.43 / -0.25 |
| `dec2` | 8000 | 0.15 | -0.11 | 0.03 / -0.05 | 0.38 / -0.17 |

Final checkpoints (10,000 iterations), measured 2026-12-07, same protocol; zero command: all five stand perfectly
still (joint speed 0):

| Run | Forward 0.3 | Backward -0.3 | Side +0.2 / -0.2 | Turn +0.8 / -0.8 |
|---|---|---|---|---|
| `nobird` | 0.15 | -0.08 | 0.02 / 0.02 | 0.00 / -0.19 |
| `stand30` (30% stand-still robots) | 0.17 | -0.16 | 0.03 / -0.04 | 0.00 / 0.00 |
| `stand30_still` (+ zero-command joint-motion penalty) | 0.19 | -0.10 | 0.01 / -0.04 | 0.00 / -0.03 |
| `gate` (+ air_time gated by progress) | 0.19 | -0.17 | **0.08 / -0.14** | 0.00 / 0.01 |
| `gate_hip` (+ looser hip roll for sidestep/turn) | 0.19 | -0.16 | **0.15 / -0.09** | 0.00 / 0.01 |

- Training curves (all 5 stable; only `dec2` collapsed): episode length ~1850-1960 of 2000 for the new runs
  (baseline ~900 of 1000); `gate` has the highest tracking rewards, but 30% stand-still robots inflate tracking
  for the `stand30*` and `gate*` runs, so the table above is the fair comparison.
- Standing still is solved (stand30, the standing penalty and the air_time gate each contributed; not separated).
- Forward/backward reach ~55-65% of the command; `gate` and `gate_hip` are the first runs that sidestep (0.08-0.15 of 0.2).
- **Turning in place is not learned at all** in the new runs: 0.0 rad/s at 0.8 commanded, at every checkpoint
  measured (gate 1000/3000/6000/9999, gate_hip 3000/9999). The earlier runs' 0.1-0.4 rad/s was a side effect of
  marching. The loose hip tolerance did not fix it, so the tight hip tolerance is not the (only) blocker.
- Older results:
- `dec2` collapsed between iterations 9000 and 9500 (policy entropy -5.2 to +2.3, episode
  length ~1735 to 331): its final checkpoint is unusable; use ~8000.
- `baseline`, `nobird` and `dec2` all marched in place at a zero command (foot up ~40% of the
  time, knee swing +-11-14 deg) and `dec2` lifts with the knee (~55 deg swing) while the
  thigh barely swings (16-19 deg), which fits the low forward speed.
- Gait at 0.3 m/s: ~3 steps/s, foot up ~0.28 s per step, lift ~6 cm.

## 5. Open questions (what I would look at next)

1. **Which change broke walking?** Last week's config (commit `86af723`, V12 robot) walked
   (0.23 m/s at a 0.3 command by iteration 1400); the "clean" config since then does not.
   Many reward and event changes landed together, so we don't know which one. The honest fix
   is ablations: start from the old config and add the changes back a few at a time,
   comparing at the same iteration.
2. **Hip roll:** replace the angle tolerance with a penalty on the actual bad behaviour
   (swing foot's sideways reach), then restore a loose hip tolerance (section 2).
3. **Step length:** nothing rewards it. A stride reward that applies only to forward and
   backward commands (a stride reward once broke turning in place) would target the
   knee-only gait directly.
4. **Turning:** the angular tracking kernel is coupled to roll/pitch rate (turning pays only
   if the body is calm), and turning in place depends on the tilted hip axis. Weak turning
   probably has more than one cause.
5. **How we compare runs:** one seed per run, at different iterations, with and without
   30% stand-still robots. Compare at the same iteration and, ideally, repeat.
6. **Instability:** `dec2` blew up late; check the entropy curve in WandB for the others,
   and keep an early checkpoint of anything that looks good.

Measurements are made with `~/fuzail/measure_policy.py` on the cluster (command tracking,
swing ranges, 16 robots per command); it is not in the repo yet.
