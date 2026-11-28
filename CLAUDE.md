# Trotter

RL walking for Trotter, a 6-DOF biped (per leg: thigh = hip pitch, hip = hip
roll, knee; no ankle), trained with mjlab 1.3.0 (MuJoCo Warp) and rsl_rl PPO.

## Layout

- `trotter_description/robot.xml` + meshes: exported from Onshape (onshape-to-robot).
- `src/trotter_rl/robot/trotter_constants.py`: the robot entity: spec edits
  (IMU site and sensors, foot sites, collision names), servo model
  (`DcMotorActuatorCfg`), init pose, action scale.
- `src/trotter_rl/tasks/velocity_env_cfg.py`: the task. Starts from mjlab's
  `make_velocity_env_cfg()` recipe and changes what differs for Trotter
  (heavily commented: each change says why). Variants for experiments live in
  `_apply_variant()` (selected with the `TROTTER_VARIANT` env var).
- `src/trotter_rl/tasks/mdp.py`: custom reward/event terms.
- `scripts/`: `play_keyboard.py` (play a checkpoint in the native viewer,
  `--variant`, `--foxglove`), real-robot bench tools (`servo_angles.py`,
  `servo_web.py`, `servo_speed_test.py`, `actuator_replay.py`, `imu_viz.py`).
- `checkpoints/` (gitignored): copied-over checkpoints worth keeping.

## Running

- Local: `uv run mjpython scripts/play_keyboard.py <model.pt>` (macOS needs mjpython).
- Training runs on the Slurm H200 cluster: `ssh slurm.login`, checkout
  `~/fuzail/trotter` (main) and `~/fuzail/trotter_exp` (experiment branches).
  `sbatch train.slurm` (10k iterations, ~3 h);
  `sbatch --export=ALL,TROTTER_VARIANT=<name> train.slurm` for a variant.
  Plain `ssh host 'sbatch ...'` has no `uv` on PATH: submit from a login
  shell (`bash -lc`). Logs: `outputs/slurm-<job>.out`, runs in
  `logs/rsl_rl/trotter_velocity/`.
- A config is built at registry import time: scripts that need a variant must
  set `TROTTER_VARIANT` before building the cfg (`trotter_flat_env_cfg()`).

## Rules for working in this repo

- Commits: never add a Co-Authored-By line. Don't commit the user's screenshots
  (`image*.png`).
- Never force-push (not even `--force-with-lease`) without asking; update a
  pushed branch by merging main into it.
- Don't switch branches in the user's working folder: use a separate worktree.
- Explain what you'll run before running it (especially training runs and
  anything that moves the real robot or writes to servo EEPROM). Keep answers short.
- Before training changes, check numbers (rewards, measurements) instead of
  guessing; measure policies with several robots per command, not one.
