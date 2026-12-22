#!/bin/bash
# Train Trotter as a batch job: keeps running when you disconnect, logs to a file.
#
#   sbatch train.slurm                                # fresh run
#   sbatch train.slurm --agent.resume True \
#       --agent.load-run <run folder> --agent.load-checkpoint model_<N>.pt
#
#   sbatch --export=ALL,TROTTER_VARIANT=max04 train.slurm   # a sweep variant
#
# Extra arguments are passed straight to `train`. Variants are defined at the
# end of src/trotter_rl/tasks/velocity_env_cfg.py; the run folder gets the
# variant's name.
# When training ends, scripts/benchmark_run.py measures the run's checkpoints: the table is
# at the end of the slurm log and in <run folder>/benchmark.md.
# Watch it:  tail -f outputs/slurm-<JOBID>.out      Stop it:  scancel <JOBID>
#SBATCH --job-name=trotter_rl
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=05:30:00                  # 10k iterations take ~3 h at ~1.05 s each, + benchmark
#SBATCH --output=outputs/slurm-%j.out
#SBATCH --error=outputs/slurm-%j.err

unset ${!SSL_*}

cd /sharchome/ft-rpd-ced-inw-de/fuzail/trotter
mkdir -p outputs

# Python block-buffers stdout when it's a file; flush each line so the log updates live.
export PYTHONUNBUFFERED=1
# Warp's kernel cache breaks on the shared /sharchome filesystem; keep it on local disk.
export WARP_CACHE_PATH=/tmp/$USER/warp_cache

uv run train Trotter-Velocity-Flat --env.scene.num-envs 8192 \
    ${TROTTER_VARIANT:+--agent.run-name "$TROTTER_VARIANT"} "$@"
train_status=$?  # the job's exit code must be training's, not the benchmark's

# Benchmark the run this job just trained. Its folder is the one training printed into this
# job's own log ("Logging experiment in directory: ..."), so parallel jobs can't mix up.
# Never fails the job.
run=$(grep -a -h -o "Logging experiment in directory: .*" \
    "$SLURM_SUBMIT_DIR/outputs/slurm-$SLURM_JOB_ID.out" "$SLURM_SUBMIT_DIR/outputs/slurm-$SLURM_JOB_ID.err" 2>/dev/null \
    | head -1 | sed "s/^Logging experiment in directory: //")
echo "=== benchmark $run"
if [ -n "$run" ] && [ -d "$run" ]; then
    uv run python scripts/benchmark_run.py "$run" || echo "benchmark failed (training is fine)"
else
    echo "run folder not found in the job log, skipping benchmark"
fi
exit $train_status
