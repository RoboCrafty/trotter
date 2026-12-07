"""Benchmark the checkpoints of one training run and print a table.

    uv run python scripts/benchmark_run.py logs/rsl_rl/trotter_velocity/2026-12-07_00-03-48_gate_hip
    uv run python scripts/benchmark_run.py RUN_DIR --checkpoints 4000 8000 last --robots 32

For every checkpoint it commands stand / forward / backward / sidestep left+right /
turn left+right (16 robots each, same commands and settings every time), and prints:

  1. tracking: achieved velocity on the commanded axis, with the % of the command
     (stand: drift speed, should be ~0),
  2. falls and joint motion (sum of joint_vel^2: high = busy legs, ~0 = standing still).

The same tables are also written to RUN_DIR/benchmark.md (change with --out).
The run name is the folder name without its timestamp. The policy step (decimation) is
read from the run's params/env.yaml, so runs trained with different steps are comparable.
Run it on the cluster (needs a GPU), e.g. through srun on any partition.
"""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

import trotter_rl.tasks  # noqa: F401  (registers Trotter-Velocity-Flat)
from trotter_rl.tasks.velocity_env_cfg import trotter_flat_env_cfg

TASK = "Trotter-Velocity-Flat"
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_")

# (label, (vx, vy, wz), index of the commanded axis in (vx, vy, wz) or None for standing)
COMMANDS = [
    ("stand", (0.0, 0.0, 0.0), None),
    ("forward 0.3", (0.3, 0.0, 0.0), 0),
    ("backward -0.3", (-0.3, 0.0, 0.0), 0),
    ("left 0.2", (0.0, 0.2, 0.0), 1),
    ("right -0.2", (0.0, -0.2, 0.0), 1),
    ("turn left 0.8", (0.0, 0.0, 0.8), 2),
    ("turn right -0.8", (0.0, 0.0, -0.8), 2),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder (contains model_*.pt and params/)")
    ap.add_argument("--checkpoints", nargs="+", default=["2000", "4000", "6000", "8000", "last"],
                    help='iterations or "last" (default: 2000 4000 6000 8000 last)')
    ap.add_argument("--robots", type=int, default=16, help="parallel robots per command")
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds before measuring")
    ap.add_argument("--seconds", type=float, default=6.0, help="seconds measured per command")
    ap.add_argument("--out", type=Path, default=None, help="markdown file (default: RUN_DIR/benchmark.md)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run = args.run.resolve()
    name = TIMESTAMP.sub("", run.name)
    available = {int(m.group(1)): p for p in run.glob("model_*.pt") if (m := re.fullmatch(r"model_(\d+)\.pt", p.name))}
    if not available:
        raise SystemExit(f"no model_*.pt in {run}")
    wanted, seen = [], set()  # wanted: (label, path)
    for c in args.checkpoints:
        n = max(available) if c == "last" else int(c)
        if n not in available:
            print(f"(no checkpoint {n} in this run, skipped)")
        elif n not in seen:
            seen.add(n)
            wanted.append((f"last ({n})" if c == "last" else str(n), available[n]))

    cfg = trotter_flat_env_cfg(play=True)
    cfg.scene.num_envs = args.robots
    env_yaml = run / "params" / "env.yaml"
    m = re.search(r"^decimation:\s*(\d+)", env_yaml.read_text(), re.M) if env_yaml.exists() else None
    if m:
        cfg.decimation = int(m.group(1))
    twist_cfg = cfg.commands["twist"]
    twist_cfg.resampling_time_range = (1e9, 1e9)  # we set the command ourselves
    twist_cfg.rel_standing_envs = 0.0
    agent = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    dt = base.step_dt
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device=args.device)
    robot = base.scene["robot"]
    twist = base.command_manager.get_term("twist")
    warm, meas = int(args.warmup / dt), int(args.seconds / dt)

    results = {}  # label -> list of per-command dicts
    for label, path in wanted:
        runner.load(str(path), load_cfg={"actor": True}, strict=True, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        rows = []
        with torch.no_grad():
            for cmd_label, cmd, axis in COMMANDS:
                env.reset()
                obs = env.get_observations()
                vel, jv, falls = [], [], 0
                for i in range(warm + meas):
                    twist.vel_command_b[:] = torch.tensor(cmd, dtype=torch.float, device=args.device)
                    obs, _, done, _ = env.step(policy(obs))
                    if i >= warm:
                        falls += int(done.sum())
                        vel.append(torch.cat([robot.data.root_link_lin_vel_b[:, :2],
                                              robot.data.root_link_ang_vel_b[:, 2:3]], dim=-1))
                        jv.append((robot.data.joint_vel**2).sum(-1))
                v = torch.stack(vel).mean((0, 1))
                rows.append({"cmd": cmd, "axis": axis, "got": v.tolist(),
                             "jv": torch.stack(jv).mean().item(), "falls": falls})
        results[label] = rows
        print(f"  measured {label}", flush=True)

    print_tables(name, dt, args, results, args.out or run / "benchmark.md")


def print_tables(name, dt, args, results, md_path):
    labels = list(results)
    title = f"{name}   (policy step {dt * 1000:.0f} ms, {args.robots} robots, {args.seconds:g} s per command)"

    def tracking_cell(row):
        if row["axis"] is None:
            speed = (row["got"][0] ** 2 + row["got"][1] ** 2) ** 0.5
            return f"drift {speed:.2f}"
        got, want = row["got"][row["axis"]], row["cmd"][row["axis"]]
        return f"{got:+.2f} {100 * got / want:3.0f}%"

    def effort_cell(row):
        fall = f"  {row['falls']} falls" if row["falls"] else ""
        return f"{row['jv']:4.0f}{fall}"

    tables = [("tracking: achieved velocity on the commanded axis (% of command)", tracking_cell),
              ("leg motion: sum(joint_vel^2), stand should be ~0 ('N falls' is added only if robots fell)", effort_cell)]
    lines = [f"# {title}", ""]
    for caption, cell in tables:
        lines += [f"**{caption}**", "", "| command | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for k, (cmd_label, _, _) in enumerate(COMMANDS):
            lines.append(f"| {cmd_label} | " + " | ".join(cell(results[lab][k]) for lab in labels) + " |")
        lines.append("")
    md_path.write_text("\n".join(lines))
    print(f"(tables written to {md_path})")

    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        console.print(f"\n[bold]{title}[/bold]")
        for caption, cell in tables:
            t = Table(title=caption, title_justify="left", header_style="bold cyan")
            t.add_column("command", no_wrap=True)
            for lab in labels:
                t.add_column(lab, justify="right", no_wrap=True)
            for k, (cmd_label, _, _) in enumerate(COMMANDS):
                t.add_row(cmd_label, *[cell(results[lab][k]) for lab in labels])
            console.print(t)
    except ImportError:  # plain text fallback
        print(f"\n{title}")
        for caption, cell in tables:
            print(f"\n{caption}")
            print(f"{'command':>16s} | " + " | ".join(f"{lab:>16s}" for lab in labels))
            for k, (cmd_label, _, _) in enumerate(COMMANDS):
                print(f"{cmd_label:>16s} | " + " | ".join(f"{cell(results[lab][k]):>16s}" for lab in labels))


if __name__ == "__main__":
    main()
