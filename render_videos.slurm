#!/bin/bash
# Render a comparison video of several training runs (see scripts/compare_runs_video.py).
# Run from the checkout whose code you want (the folder holding scripts/), e.g.:
#
#   cd ~/fuzail/trotter_gh
#   sbatch render_videos.slurm ../trotter_g/logs/rsl_rl/trotter_velocity/*gate \
#       ../trotter_gh/logs/rsl_rl/trotter_velocity/*gate_hip --out compare.mp4
#
# Extra arguments go straight to the script (--checkpoints, --seconds, --cols ...).
# Log: outputs/video-<job>.out. Needs a GPU only for the policy; set MUJOCO_GL=osmesa
# (sbatch --export=ALL,MUJOCO_GL=osmesa ...) if the node has no EGL.
#SBATCH --job-name=trotter_video
#SBATCH --partition=a6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/video-%j.out
#SBATCH --error=outputs/video-%j.err

unset ${!SSL_*}
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export WARP_CACHE_PATH=/tmp/$USER/warp_cache_video
uv run python scripts/compare_runs_video.py "$@"
