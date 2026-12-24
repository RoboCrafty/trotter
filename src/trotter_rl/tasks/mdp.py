"""Custom MDP terms for Trotter (things mjlab doesn't provide out of the box).

"MDP" (Markov Decision Process) is the RL name for the task definition:
observations, actions, rewards, terminations... mjlab keeps its term functions
in modules called `mdp`, so we do the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.tasks.velocity.mdp import variable_posture
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values
from mjlab.utils.noise.noise_cfg import NoiseModelCfg
from mjlab.utils.noise.noise_model import NoiseModel


class ScaledUniformNoise(NoiseModel):
    """The configured noise times a per-robot level, drawn uniform in [0, 1] at each reset.

    One robot trains with nearly clean sensors, another with the full noise: the policy sees a
    range around the real sensor (experiment realnoise), not one fixed noise level.
    """

    def __init__(self, noise_model_cfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        self._level = torch.rand((num_envs, 1), device=device)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._level[ids] = torch.rand_like(self._level[ids])

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        noise = self._noise_model_cfg.noise_cfg.apply(torch.zeros_like(data))
        return data + self._level * noise


@dataclass(kw_only=True)
class ScaledUniformNoiseCfg(NoiseModelCfg, class_type=ScaledUniformNoise):
    pass

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command, plus a share of pure turn-in-place commands.

    Uniform sampling of (vx, vy, wz) almost never gives "turn, don't walk"
    (~2% of commands), so that skill never gets trained. Here each resample
    turns a fraction `rel_turn_in_place_envs` of the robots into a pure turn:
    vx = vy = 0, |wz| uniform in `turn_in_place_range`, random direction.
    """

    cfg: TurnInPlaceVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        pick = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_turn_in_place_envs
        ids = env_ids[pick]
        if len(ids) == 0:
            return
        rate = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.turn_in_place_range)
        sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, :2] = 0.0
        self.vel_command_b[ids, 2] = rate * sign
        self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_turn_in_place_envs: float = 0.15
    turn_in_place_range: tuple[float, float] = (0.4, 1.0)  # |wz| [rad/s]

    def build(self, env: ManagerBasedRlEnv) -> TurnInPlaceVelocityCommand:
        return TurnInPlaceVelocityCommand(self, env)


class foot_flat:
    """Penalize a tilted sole while the foot is on the ground.

    Cost per foot in contact = sin^2(tilt), where tilt is the angle between
    the sole's normal and straight up (12 deg -> 0.043). Trotter has no ankle,
    so a foot can only be flat when its leg is vertical: this also stops the
    knock-kneed stance checkpoint 2750 learned (hip roll ~12 deg inward, feet
    4.5 cm from the center instead of 10, standing on their outer edges).

    The sole normal is measured once, in each foot body's own frame, at the
    default pose (all joints 0, where the soles are flat on the ground).
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        import mujoco

        from trotter_rl.robot.trotter_constants import get_spec

        model = get_spec().compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        robot = env.scene["robot"]
        self._body_ids, normals = [], []
        for geom in cfg.params["foot_geoms"]:
            body = model.geom_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
            self._body_ids.append(robot.body_names.index(name))
            # World "up" expressed in the foot body's frame at the default pose.
            normals.append(data.xmat[body].reshape(3, 3).T @ [0.0, 0.0, 1.0])
        self._normals_b = torch.tensor(np.array(normals), dtype=torch.float32, device=env.device)

    def __call__(
        self, env: ManagerBasedRlEnv, sensor_name: str, foot_geoms: tuple[str, ...]
    ) -> torch.Tensor:
        del foot_geoms  # Used in __init__.
        from mjlab.utils.lab_api.math import quat_apply

        quat = env.scene["robot"].data.body_link_quat_w[:, self._body_ids]  # [N, 2, 4]
        normal_w = quat_apply(quat, self._normals_b.expand(quat.shape[0], -1, -1))
        sin2_tilt = torch.sum(torch.square(normal_w[..., :2]), dim=-1)  # [N, 2]
        in_contact = env.scene[sensor_name].data.current_contact_time > 0.0
        return torch.sum(sin2_tilt * in_contact, dim=1)


def feet_air_time_grounded(env: ManagerBasedRlEnv, sensor_name: str, **kwargs) -> torch.Tensor:
    """mjlab's `feet_air_time`, but paying nothing while both feet are airborne.

    mjlab's version pays per foot in the air, both at once included, which an
    earlier Trotter run exploited by hopping. Walking always keeps one foot
    down, so this changes nothing for a real gait. `kwargs` are passed through
    (threshold_min, threshold_max, command_name, command_threshold).
    """
    from mjlab.tasks.velocity.mdp import feet_air_time

    reward = feet_air_time(env, sensor_name, **kwargs)
    grounded = (env.scene[sensor_name].data.current_contact_time > 0.0).any(dim=1)
    return reward * grounded.float()


def feet_air_time_progress(
    env: ManagerBasedRlEnv, sensor_name: str, command_name: str, floor: float = 0.25, **kwargs
) -> torch.Tensor:
    """`feet_air_time_grounded`, scaled by how much of the command the robot actually achieves.

    Before, stepping paid the same whether the robot moved or not, so marching in
    place (which the 2026-12-06 runs did) earned more than velocity tracking did
    (air_time 1.37 vs linear tracking 0.78 per episode). Now the reward is
    multiplied by floor + (1 - floor) * progress, where progress (0..1) is the
    fraction of the command achieved in its own direction:
      - linear (forward, backward, sideways): v . c / |c|^2, if |c| >= 0.05 m/s
      - turning: w * c_yaw / c_yaw^2, if |c_yaw| >= 0.1 rad/s
    averaged over whichever of the two the command asks for. Marching in place
    earns `floor`; moving at the commanded speed earns the full reward. The
    floor keeps young policies, which can't move yet, stepping at all (a hard
    cut-off made policies freeze before).
    """
    reward = feet_air_time_grounded(env, sensor_name, command_name=command_name, **kwargs)
    command = env.command_manager.get_command(command_name)
    robot = env.scene["robot"].data
    cmd_lin, cmd_yaw = command[:, :2], command[:, 2]
    lin_sq = torch.sum(cmd_lin**2, dim=1)
    lin_active = (lin_sq >= 0.05**2).float()
    lin_progress = torch.clamp(torch.sum(robot.root_link_lin_vel_b[:, :2] * cmd_lin, dim=1) / lin_sq.clamp(min=1e-6), 0.0, 1.0)
    yaw_active = (cmd_yaw.abs() >= 0.1).float()
    yaw_progress = torch.clamp(robot.root_link_ang_vel_b[:, 2] * cmd_yaw / cmd_yaw.square().clamp(min=1e-6), 0.0, 1.0)
    progress = (lin_progress * lin_active + yaw_progress * yaw_active) / (lin_active + yaw_active).clamp(min=1.0)
    return reward * (floor + (1.0 - floor) * progress)


class trotter_posture(variable_posture):
    """mjlab's `variable_posture`, with a looser tolerance for chosen joints while sidestepping or turning.

    Hip roll is tight (0.08 rad, 4.6 deg) so walking forward can't swing the legs
    outward (a stiff "broken leg" walk, see velocity_env_cfg.py). But sidestepping
    and turning (no hip yaw joint) need hip roll: a 5 cm sideways step is ~15 deg.
    When the command has a sideways part (|vy| >= 0.05) or a turn (|yaw| >= 0.1),
    the `std_walking_lateral` tolerances replace `std_walking`. Standing and
    running (>= 1.5 m/s total) keep their own.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        asset = env.scene[cfg.params["asset_cfg"].name]
        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        _, _, std_lateral = resolve_matching_names_values(
            data=cfg.params["std_walking_lateral"], list_of_strings=joint_names
        )
        self.std_walking_lateral = torch.tensor(std_lateral, device=env.device, dtype=torch.float32)

    def __call__(  # noqa: PLR0913
        self, env, std_standing, std_walking, std_running, std_walking_lateral, asset_cfg, command_name,
        walking_threshold: float = 0.5, running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running, std_walking_lateral  # Built in __init__.
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        total_speed = torch.norm(command[:, :2], dim=1) + command[:, 2].abs()
        standing = (total_speed < walking_threshold).float().unsqueeze(1)
        running = (total_speed >= running_threshold).float().unsqueeze(1)
        walking = 1.0 - standing - running
        lateral = ((command[:, 1].abs() >= 0.05) | (command[:, 2].abs() >= 0.1)).float().unsqueeze(1)
        std_w = self.std_walking * (1.0 - lateral) + self.std_walking_lateral * lateral
        std = self.std_standing * standing + std_w * walking + self.std_running * running
        error_squared = torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - self.default_joint_pos[:, asset_cfg.joint_ids])
        return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


def knee_bird_bend(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize bending the knees the "bird" way (negative angle).

    Positive knee angles swing the shin backward like a human knee; negative
    ones swing it forward. On the V8 leg the bird way lifted the foot more
    per degree (see README), so policies used it. Cost = sum over knees of how far they bend the bird way [rad], e.g.
    20 deg costs 0.35; any amount the human way costs nothing. Linear, not
    squared: a squared cost made small and medium bird bends nearly free.
    """
    knee = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.clamp(-knee, min=0.0), dim=1)


def standing_joint_motion(
    env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg, threshold: float = 0.05
) -> torch.Tensor:
    """Penalize moving the joints while the command is (nearly) zero.

    Cost = sum over joints of velocity^2 [rad^2/s^2], only for robots whose command
    (vx, vy, yaw) is shorter than `threshold`. Zero while walking or turning, so it
    never taxes a step that was asked for. The policies of 2026-12-06 marched in
    place at a zero command with a cost of 14-19 here (nothing asked for that).
    """
    command = env.command_manager.get_command(command_name)
    standing = torch.linalg.norm(command[:, :3], dim=1) < threshold
    joint_vel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return standing.float() * torch.sum(torch.square(joint_vel), dim=1)


class track_velocity_averaged:
    """Velocity tracking on the base velocity averaged over about one step, not at each instant.

    mjlab's tracking terms score the velocity of this very moment. An ankle-less biped lurches
    with every step, so a walker that follows the command on average still loses half the reward:
    measured 2026-12-22 (hip_open 6000, 0.22 m/s at a 0.3 command), it got 52% of the loose
    linear term instead of the 94% its mean speed is worth, and standing still earned the same
    total as walking (5.00 vs 5.00 per step). The averaged terms put the walker 0.5-1.4 ahead.

    The average is exponential (time constant `tau`, 0.3 s ~ one step), kept per robot and
    cleared at reset. After a new command it lags for ~tau, the same for every policy.
      kind="linear":  exp(-|command_xy - mean v_xy|^2 / std^2)   (vertical speed no longer counts)
      kind="angular": exp(-((command_yaw - mean yaw rate)^2 + roll/pitch rate^2) / std^2)
      kind="yaw":     exp(-(command_yaw - mean yaw rate)^2 / std^2)   (for a strict term: no wobble in it)
    Roll and pitch rates stay instantaneous on purpose: with a yaw-only term earlier policies
    jittered (see velocity_env_cfg.py). Rewards only: the policy's inputs don't change.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self._avg = torch.zeros(env.num_envs, 3, device=env.device)
        self._kind = cfg.params["kind"]
        self._linear = self._kind == "linear"
        assert self._kind in ("linear", "angular", "yaw")

    def reset(self, env_ids=None) -> None:
        self._avg[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRlEnv, kind: str, std: float, command_name: str, tau: float = 0.3) -> torch.Tensor:
        del kind  # Used in __init__.
        robot = env.scene["robot"].data
        command = env.command_manager.get_command(command_name)
        vel = robot.root_link_lin_vel_b if self._linear else robot.root_link_ang_vel_b
        self._avg += min(env.step_dt / tau, 1.0) * (vel - self._avg)
        if self._linear:
            error = torch.sum(torch.square(command[:, :2] - self._avg[:, :2]), dim=1)
        elif self._kind == "yaw":
            error = torch.square(command[:, 2] - self._avg[:, 2])
        else:
            error = torch.square(command[:, 2] - self._avg[:, 2]) + torch.sum(torch.square(vel[:, :2]), dim=1)
        return torch.exp(-error / std**2)


class servo_effort:
    """Penalize servo torque close to the stall torque, and log how hard the servos work.

    The servo model caps the torque but using all of it costs nothing, and yawfine 7499 walks
    with the hip-roll servos at ~96% of stall (top 10% of the time; some joint above 80% for
    41-48% of the time). On the real robot (2026-12-23) that leaves nothing to catch a fall:
    10-17 A peaks, supply down to 5.2-6.1 V, a fall within seconds of every walk command.
    Cost = sum over joints of max(0, |torque| / stall - margin)^2, stall = kt * 7.4 V / R of
    each joint's servo (C044 1.90 N m, C046 knees 1.46 N m): free below `margin`, 0.13 per
    joint at 96% with margin 0.6.

    Logged to W&B (means over all robots, per step):
      Metrics/effort_thigh, effort_hip, effort_knee: mean |torque| / stall
      Metrics/effort_over_80: share of robots with a joint above 80% of stall
      Metrics/servo_current_mean, servo_current_p99: estimated total current sum(|torque| / kt) [A]
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        robot = env.scene["robot"]
        n = len(robot.joint_names)
        self._stall = torch.zeros(n, device=env.device)
        self._kt = torch.zeros(n, device=env.device)
        for act in robot.actuators:
            bam = act._bam_model
            self._stall[act.target_ids] = float(bam.kt.value) * 7.4 / float(bam.R.value)
            self._kt[act.target_ids] = float(bam.kt.value)
        assert (self._stall > 0).all(), self._stall
        self._groups = {k: [i for i, name in enumerate(robot.joint_names) if k in name] for k in ("thigh", "hip", "knee")}

    def reset(self, env_ids=None) -> None:
        del env_ids

    def __call__(self, env: ManagerBasedRlEnv, margin: float = 0.6) -> torch.Tensor:
        torque = env.scene["robot"].data.qfrc_actuator[:, -len(self._stall):].abs()
        # effort_ramp (2026-12-24): from iteration 2280 every effort/current metric logged nan, because
        # one robot with a NaN torque makes the mean over all robots NaN (and its penalty NaN goes into
        # the reward). Robots with a non-finite torque are left out of the metrics, get no penalty, and
        # are counted in Metrics/effort_nan_robots (nan_detection resets them once their state goes NaN).
        ok = torch.isfinite(torque).all(dim=1)
        torque = torch.where(ok.unsqueeze(1), torque, torch.zeros_like(torque))
        effort = torque / self._stall
        current = torch.sum(torque / self._kt, dim=1)
        log = env.extras["log"]
        log["Metrics/effort_nan_robots"] = (~ok).float().sum()
        if ok.any():
            for name, ids in self._groups.items():
                log[f"Metrics/effort_{name}"] = effort[ok][:, ids].mean()
            log["Metrics/effort_over_80"] = (effort[ok] > 0.8).any(dim=1).float().mean()
            log["Metrics/servo_current_mean"] = current[ok].mean()
            log["Metrics/servo_current_p99"] = torch.quantile(current[ok], 0.99)
        return torch.sum(torch.square(torch.clamp(effort - margin, min=0.0)), dim=1)


def standing_envs_curriculum(env: ManagerBasedRlEnv, env_ids, command_name: str, stages: list[dict]) -> torch.Tensor:
    """Set the share of stand-still robots (rel_standing_envs) by training step (experiment bootstrap).

    Same schedule idea as microduck: few standing robots while the gait forms, more once it walks.
    `stages`: [{"step": env steps, "rel_standing_envs": share}, ...] in increasing step order.
    """
    del env_ids
    cfg = env.command_manager.get_term(command_name).cfg
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            cfg.rel_standing_envs = stage["rel_standing_envs"]
    return torch.tensor([cfg.rel_standing_envs])
