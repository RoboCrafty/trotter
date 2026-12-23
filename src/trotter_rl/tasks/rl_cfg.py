"""PPO training settings for the Trotter velocity task.

`register_mjlab_task` (see __init__.py) hands this config to mjlab's runner.
The values follow mjlab's Unitree Go1 velocity config, a well-tested starting
point for a small legged robot. Tune from here once training runs.
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def trotter_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO runner configuration for the Trotter velocity task."""
    return RslRlOnPolicyRunnerCfg(
        # Actor: observations -> action mean. Std is a single learned scalar per
        # action dimension, starting at 1.0 for broad early exploration.
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        # Critic: observations -> value estimate.
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            # "adaptive" adjusts the learning rate to keep KL near desired_kl.
            schedule="adaptive",
            # Experiment ppo10ms: these were set for a 20 ms policy step and not changed when it
            # went to 10 ms (dec2), which halved every time scale in seconds: how far ahead
            # rewards count (gamma 0.99: ~2 s -> ~1 s), the advantage window (lam) and the
            # rollout (24 steps: 0.48 s -> 0.24 s, less than one step of a walk). A step costs
            # now and pays back over the next second; standing pays at once. Restored in
            # seconds: gamma 0.995, lam 0.975, 48 steps per iteration (below).
            gamma=0.995,
            lam=0.975,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        # Actions are clipped to +-5 (x 0.5 rad action scale = +-2.5 rad, past every joint limit).
        # Without a clip, a robot now and then produced enormous actions; action_rate_l2 then
        # reached -2.8e10, the value loss 1e27, and the run degraded until the noise std went
        # invalid ("normal expects all elements of std >= 0.0": ppo10ms at 7496, hip_open at 9999).
        clip_actions=5.0,
        experiment_name="trotter_velocity",
        wandb_project="mjlab_trotter",
        # Don't upload checkpoints (.pt, ~4.4 MB each, one every save_interval)
        # or exported .onnx files to wandb; metrics are still logged. The files
        # stay on the training machine in logs/rsl_rl/trotter_velocity/.
        upload_model=False,
        save_interval=50,
        num_steps_per_env=48,
        max_iterations=10_000,
    )
