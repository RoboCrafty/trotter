"""One video that compares several training runs at several checkpoints (run it on the server).

Every run folder is played through the same schedule (stand, forward, backward, sideways
left, sideways right, turn left, turn right). Runs are shown side by side in a grid, one
section per checkpoint, labelled with the run name (taken from the folder name), the
checkpoint, the commanded velocity and the velocity the robot actually achieves.

    # on the cluster, from any Trotter checkout. Fastest: one job per checkpoint in parallel,
    # then the pieces are joined into compare.mp4 (about 10 min for 7 runs x 5 checkpoints):
    bash render_compare_all.sh compare.mp4 RUN_DIR [RUN_DIR ...]
    # or a single job:
    sbatch render_videos.slurm logs/rsl_rl/trotter_velocity/*gate* logs/rsl_rl/trotter_velocity/*dec2 \\
        --out compare.mp4
    # or interactively:
    srun -p h200 --gres=gpu:1 --pty bash -lc 'uv run python scripts/compare_runs_video.py \\
        RUN_DIR [RUN_DIR ...] --out compare.mp4'

    --checkpoints 2000 4000 6000 8000 last   (default; a missing one shows as "missing")
    --seconds 4        per command (a full pass is ~26 s per checkpoint)
    --fps 25   --cols 4   --width 320 --height 240

RUN_DIR is a run folder, e.g. logs/rsl_rl/trotter_velocity/2026-12-06_21-57-56_gate. The run
name is the folder name without the timestamp ("gate"). Shell globs work, and so do runs
from different checkouts (give full paths). The policy step (decimation) is read from each
run's params/env.yaml, so runs trained at 10 ms and 20 ms steps both play correctly. Other
settings (rewards, delays) come from the checkout you run this in; they only matter for
training. No pushes, no sensor noise (the same "play" config as play_keyboard.py).

Headless rendering: MUJOCO_GL=egl is set on Linux unless you set it yourself. Rendering is
fast (10 ms a frame) only on nodes whose GPU has graphics support (the a6000 partition and the
login nodes); on the h200 nodes EGL falls back to software and takes 200 ms a frame, so use
the a6000 partition. `--join A.mp4 B.mp4 ... --out all.mp4` just joins finished pieces.
"""

import argparse
import collections
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

import imageio.v2 as imageio
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from PIL import Image, ImageDraw, ImageFont

import trotter_rl.tasks  # noqa: F401  (registers Trotter-Velocity-Flat)
from trotter_rl.tasks.velocity_env_cfg import trotter_flat_env_cfg

TASK = "Trotter-Velocity-Flat"
# (label, (vx [m/s], vy [m/s], yaw rate [rad/s])). vy > 0 = left, yaw > 0 = turn left.
COMMANDS = [
    ("stand still", (0.0, 0.0, 0.0)),
    ("forward 0.3 m/s", (0.3, 0.0, 0.0)),
    ("backward 0.3 m/s", (-0.3, 0.0, 0.0)),
    ("sideways left 0.2 m/s", (0.0, 0.2, 0.0)),
    ("sideways right 0.2 m/s", (0.0, -0.2, 0.0)),
    ("turn left 0.8 rad/s", (0.0, 0.0, 0.8)),
    ("turn right 0.8 rad/s", (0.0, 0.0, -0.8)),
]
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_")


class Run:
    """One training run folder: its name, checkpoints, policy step, and a ready env."""

    def __init__(self, path: Path, args, device: str):
        self.path = path
        self.name = TIMESTAMP.sub("", path.name)
        self.checkpoints = {int(m.group(1)): p for p in path.glob("model_*.pt")
                            if (m := re.fullmatch(r"model_(\d+)\.pt", p.name))}
        self.device = device
        cfg = trotter_flat_env_cfg(play=True)
        cfg.scene.num_envs = 1
        env_yaml = path / "params" / "env.yaml"
        decimation = re.search(r"^decimation:\s*(\d+)", env_yaml.read_text(), re.M) if env_yaml.exists() else None
        if decimation:
            cfg.decimation = int(decimation.group(1))
        twist = cfg.commands["twist"]
        twist.resampling_time_range = (1e9, 1e9)  # we set the command ourselves
        twist.rel_standing_envs = 0.0
        cfg.viewer.width, cfg.viewer.height = args.width, args.height
        cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = args.distance, args.elevation, args.azimuth
        agent_cfg = load_rl_cfg(TASK)
        base = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
        self.env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        self.runner = runner_cls(self.env, asdict(agent_cfg), device=device)
        self.step_dt = base.step_dt
        self.policy = None

    def checkpoint_for(self, wanted: str):
        """(label, path) for "2000" or "last", or None if the run doesn't have it."""
        if not self.checkpoints:
            return None
        n = max(self.checkpoints) if wanted == "last" else int(wanted)
        return (f"last ({n})" if wanted == "last" else str(n)), self.checkpoints.get(n)

    def load(self, ckpt: Path):
        self.runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=self.device)
        self.policy = self.runner.get_inference_policy(device=self.device)

    @torch.no_grad()
    def play(self, args) -> list[list[np.ndarray]]:
        """Frames per command (list of lists of HxWx3 images), with the label drawn on each."""
        env = self.env
        base = env.unwrapped
        twist = base.command_manager.get_term("twist")
        robot = base.scene["robot"]
        env.reset()
        obs = env.get_observations()
        sections, recent = [], collections.deque(maxlen=max(1, int(0.5 / self.step_dt)))
        for label, cmd in COMMANDS:
            seconds = args.seconds if label != "stand still" else min(args.seconds, 2.0)
            n_frames, frames, steps_done = int(seconds * args.fps), [], 0
            for k in range(1, n_frames + 1):
                while steps_done < k / (args.fps * self.step_dt):  # simulate up to frame k's time
                    twist.vel_command_b[:] = torch.tensor(cmd, device=self.device, dtype=torch.float)
                    obs, _, _, _ = env.step(self.policy(obs))
                    recent.append(torch.cat([robot.data.root_link_lin_vel_b[0, :2], robot.data.root_link_ang_vel_b[0, 2:3]]))
                    steps_done += 1
                got = torch.stack(list(recent)).mean(0).cpu().tolist()
                frames.append((base.render().copy(), got))
            sections.append((label, cmd, frames))
        return sections


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def label_tile(img: np.ndarray, top: str, bottom: str) -> Image.Image:
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    f = font(13)
    for text, y in ((top, 2), (bottom, im.height - 18)):
        draw.rectangle([0, y - 1, im.width, y + 15], fill=(0, 0, 0))
        draw.text((4, y), text, fill=(255, 255, 255), font=f)
    return im


def join_videos(parts: list[str], out: str) -> None:
    """Concatenate videos made with the same settings (no re-encoding)."""
    import subprocess
    import tempfile

    import imageio_ffmpeg

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(f"file '{Path(p).resolve()}'\n" for p in parts)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy", out],
                   check=True, capture_output=True)
    print(f"Joined {len(parts)} videos into {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help="run folders (logs/rsl_rl/trotter_velocity/<time>_<name>)")
    parser.add_argument("--join", nargs="+", metavar="MP4", help="only join these finished videos into --out")
    parser.add_argument("--out", default="compare.mp4")
    parser.add_argument("--checkpoints", nargs="+", default=["2000", "4000", "6000", "8000", "last"])
    parser.add_argument("--seconds", type=float, default=4.0, help="per command")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--distance", type=float, default=0.9)
    parser.add_argument("--elevation", type=float, default=-20.0)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    t0 = time.time()
    if args.join:
        join_videos(args.join, args.out)
        return
    if not args.runs:
        parser.error("give at least one run folder (or --join)")

    paths = [Path(p) for p in args.runs if (Path(p) / "params").exists() or list(Path(p).glob("model_*.pt"))]
    skipped = [p for p in args.runs if Path(p) not in paths]
    if skipped:
        print("Not run folders, skipped:", *skipped)
    if not paths:
        sys.exit("No run folders given.")
    print(f"Building {len(paths)} environments...")
    runs = [Run(p, args, args.device) for p in paths]
    names = [r.name for r in runs]
    print("Runs:", ", ".join(names))

    rows = -(-len(runs) // args.cols)
    banner = 36
    out_w, out_h = args.cols * args.width, banner + rows * args.height
    out_w, out_h = out_w - out_w % 2, out_h - out_h % 2  # even sizes for the video codec
    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=7, macro_block_size=1)
    big = font(22)

    for wanted in args.checkpoints:
        # 1. Play every run at this checkpoint (frames kept in memory for this checkpoint only).
        played = []
        for run in runs:
            found = run.checkpoint_for(wanted)
            if found is None or found[1] is None:
                played.append((found[0] if found else wanted, None))
                print(f"  {run.name}: no checkpoint {wanted}")
                continue
            label, path = found
            run.load(path)
            print(f"  {run.name} @ {label}: playing ({time.time() - t0:.0f} s elapsed)")
            played.append((label, run.play(args)))
        # 2. Write the grid video for this checkpoint, command by command.
        for ci, (cmd_label, cmd) in enumerate(COMMANDS):
            n_frames = next((len(p[1][ci][2]) for p in played if p[1] is not None), 0)
            for fi in range(n_frames):
                canvas = Image.new("RGB", (out_w, out_h), (20, 20, 20))
                ImageDraw.Draw(canvas).text((8, 6), f"checkpoint {wanted}    command: {cmd_label}", fill=(255, 255, 0), font=big)
                for idx, (run, (label, data)) in enumerate(zip(runs, played)):
                    x, y = (idx % args.cols) * args.width, banner + (idx // args.cols) * args.height
                    if data is None:
                        tile = label_tile(np.full((args.height, args.width, 3), 60, np.uint8), run.name, "missing")
                    else:
                        img, got = data[ci][2][fi]
                        bottom = f"cmd {cmd[0]:+.1f} {cmd[1]:+.1f} {cmd[2]:+.1f} | got {got[0]:+.2f} {got[1]:+.2f} {got[2]:+.2f}"
                        tile = label_tile(img, f"{run.name} @ {label}", bottom)
                    canvas.paste(tile, (x, y))
                writer.append_data(np.asarray(canvas))
        del played
    writer.close()
    for run in runs:
        run.env.close()
    print(f"Wrote {args.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
