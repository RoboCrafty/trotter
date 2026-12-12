"""Export a checkpoint's actor to a small .npz for pi_policy.py (numpy only).

    uv run python scripts/export_policy.py checkpoints/clean_bam_model_3000.pt
    # -> checkpoints/clean_bam_model_3000.npz

Saves the actor MLP (weights, biases, activation), the input layout (terms,
sizes, history lengths, in mjlab's order), the action scale and clipping, and
the joint order. Then checks the numpy forward pass against the PyTorch policy
on random inputs.
"""

import argparse
import json
import re
import os
import sys
from dataclasses import asdict

import numpy as np
import torch

import trotter_rl.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from trotter_rl.robot.trotter_constants import TROTTER_ACTION_SCALE
from trotter_rl.tasks.velocity_env_cfg import trotter_flat_env_cfg

sys.path.insert(0, os.path.dirname(__file__))
from pi_policy import NumpyPolicy  # noqa: E402

TASK = "Trotter-Velocity-Flat"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--out", help="default: the checkpoint path with .npz")
    parser.add_argument("--dt", type=float, help="policy step in seconds (default: decimation in the run's "
                        "params/env.yaml next to the checkpoint x the simulation step)")
    args = parser.parse_args()

    cfg = trotter_flat_env_cfg(play=True)
    cfg.scene.num_envs = 1
    agent = load_rl_cfg(TASK)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device="cpu")
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    om = env.unwrapped.observation_manager
    names = om.active_terms["actor"]
    dims = om.group_obs_term_dim["actor"]
    layout = []
    for name, dim in zip(names, dims):
        h = cfg.observations["actor"].terms[name].history_length or 1
        layout.append([name, int(np.prod(dim)) // h, h])
    robot = env.unwrapped.scene["robot"]
    assert torch.all(robot.data.default_joint_pos == 0), "pi_policy assumes the standing pose is all zeros"
    if agent.actor.obs_normalization:
        sys.exit("Observation normalization is on: not supported by this export yet.")

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    arrays = {}
    for i, idx in enumerate(layers):
        arrays[f"w{i}"] = sd[f"mlp.{idx}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"mlp.{idx}.bias"].numpy().astype(np.float32)
    meta = {
        "checkpoint": os.path.basename(args.checkpoint),
        "layout": layout,  # [term, size per reading, history length], in input order
        "joints": [n.removeprefix("joint_") for n in robot.joint_names],
        "activation": agent.actor.activation,
        "n_layers": len(layers),
        "action_scale": float(TROTTER_ACTION_SCALE),
        "clip_actions": agent.clip_actions,
    }
    # The policy step the policy was TRAINED with (10 ms for runs since dec2, 20 ms before). pi_policy.py
    # must run it at the same rate: the observation delays, the gait timing and the target hold
    # all depend on it. Not this checkout's config (it may differ from the run's).
    sim_dt = env.unwrapped.step_dt / cfg.decimation
    env_yaml = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "params", "env.yaml")
    m = re.search(r"^decimation:\s*(\d+)", open(env_yaml).read(), re.M) if os.path.exists(env_yaml) else None
    if args.dt:
        policy_dt = args.dt
    elif m:
        policy_dt = int(m.group(1)) * sim_dt
    else:
        policy_dt = env.unwrapped.step_dt
        print(f"WARNING: no params/env.yaml next to the checkpoint: policy step {policy_dt * 1000:.0f} ms is from "
              "this checkout's config. Check it, or pass --dt (0.01 for runs since dec2, 0.02 before).")
    meta["policy_dt"] = round(policy_dt, 6)
    print(f"Policy step: {policy_dt * 1000:.0f} ms")
    out = args.out or os.path.splitext(args.checkpoint)[0] + ".npz"
    np.savez(out, meta=json.dumps(meta), **arrays)

    # Check: numpy vs PyTorch on random inputs.
    npol = NumpyPolicy(out)
    obs = env.get_observations()
    x = np.random.default_rng(0).normal(size=(20, obs["actor"].shape[1])).astype(np.float32)
    worst = 0.0
    for row in x:
        obs["actor"][0] = torch.from_numpy(row)
        with torch.no_grad():
            ref = policy(obs)[0].numpy()
        worst = max(worst, float(np.abs(npol(row) - ref).max()))
    print("Inputs:", ", ".join(f"{n} {d}x{h}" if h > 1 else f"{n} {d}" for n, d, h in layout))
    print(f"Saved {out}; numpy vs torch max difference {worst:.2e}")
    if worst > 1e-4:
        sys.exit("Mismatch: don't use this export.")


if __name__ == "__main__":
    main()
