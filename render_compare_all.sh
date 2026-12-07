#!/bin/bash
# Render the comparison video in parallel: one job per checkpoint, then join them.
#
#   bash render_compare_all.sh OUT.mp4 RUN_DIR [RUN_DIR ...]
#
# CKPTS="2000 6000 last" bash ...   changes the checkpoints; EXTRA="--seconds 3" adds options.
# Pieces are OUT_part_<checkpoint>.mp4 next to OUT.mp4 (kept). Jobs run on the a6000
# partition (fast headless rendering, see scripts/compare_runs_video.py).
set -eu
out=$(realpath -m "$1"); shift
ckpts=${CKPTS:-"2000 4000 6000 8000 last"}
mkdir -p outputs
parts=(); ids=""
for c in $ckpts; do
    part="${out%.mp4}_part_$c.mp4"
    j=$(sbatch --parsable --job-name="video_$c" render_videos.slurm "$@" --checkpoints "$c" --out "$part" ${EXTRA:-})
    echo "checkpoint $c: job $j"
    parts+=("$part"); ids="$ids:$j"
done
j=$(sbatch --parsable --dependency=afterok$ids --partition=a6000 --job-name=video_join \
    --output=outputs/video-join-%j.out --error=outputs/video-join-%j.err \
    --wrap "bash -c 'cd $PWD && unset \${!SSL_*} && uv run python scripts/compare_runs_video.py --join ${parts[*]} --out $out'")
echo "join job $j -> $out"
