"""Trotter velocity task: walk at whatever velocity the command asks for.

How mjlab tasks are built
=========================
An mjlab task ("environment") is described by one big config object,
`ManagerBasedRlEnvCfg`. It's split into sections, each handled by a *manager*
(the part of mjlab that runs that section every step):

    scene          what's in the world: terrain, robot, sensors
    actions        how the policy's output becomes motor targets
    commands       the goal given to the robot (here: a target velocity)
    observations   what the policy gets to see each step
    rewards        what earns/costs points (this is what defines "good walking")
    terminations   when an episode ends early (e.g. the robot fell)
    events         random things that happen: resets, pushes, randomized friction
    curriculum     rules that make the task harder as training improves

Each section is a dict of *terms*: {"name": SomeTermCfg(func=..., params=...)}.
Every term points at a function (`func`) that mjlab calls with `params`. That's
the whole pattern: to change behaviour you add, remove or tweak terms.

We don't write all of this from scratch. mjlab's built-in velocity task
(`make_velocity_env_cfg()`, used by G1, Go1, ANYmal...) already contains a good
set of terms. It leaves robot-specific blanks marked "# Set per-robot". This
file starts from that recipe, fills in the blanks for Trotter, and adjusts the
parts that don't fit a small robot.

Read mjlab's recipe next to this file:
    .venv/lib/python3.12/site-packages/mjlab/tasks/velocity/velocity_env_cfg.py
"""

import dataclasses
import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.config import flat, random_rough
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise.noise_cfg import UniformNoiseCfg

from bam.mjlab import bam_init

from trotter_rl.tasks import mdp as trotter_mdp
from trotter_rl.robot.trotter_constants import (
    TROTTER_ACTION_SCALE,
    get_trotter_robot_cfg,
)

# Names defined in robot/trotter_constants.py.
BASE_BODY = "base_link"
FOOT_SITES = ("left_foot", "right_foot")
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")


def trotter_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Trotter walking on flat ground.

    Args:
        play: False = config for training. True = config for watching a trained
            policy (no time limit, no random pushes, no sensor noise).
    """
    cfg = make_velocity_env_cfg()
    # Policy step 10 ms (100 Hz) instead of the recipe 20 ms: 2 physics steps of 5 ms.
    cfg.decimation = 2

    ##
    # Scene: flat ground + our robot + sensors.
    ##

    # robust_v1: mildly uneven ground instead of a perfectly flat plane. The recipe's rough
    # terrain (stairs up to 10 cm, slopes up to 45 deg, bumps of 2-10 cm) is made for a 1.3 m
    # humanoid; for a 0.34 m robot it would be impossible. Here: 40% flat tiles, 30% bumps of at
    # most 6 mm and 30% of at most 12 mm (a few % of its height), smoothed over ~20 cm so they
    # are gentle undulations rather than spikes. No stairs, no slopes. Fixed difficulty (no
    # terrain curriculum). Heights are random per tile at startup.
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=4,
        num_cols=8,
        sub_terrains={
            "flat": flat(proportion=0.4),
            "bumps_6mm": random_rough(
                proportion=0.3, noise_range=(0.0, 0.006), noise_step=0.002, vertical_scale=0.001,
                horizontal_scale=0.1, downsampled_scale=0.2, border_width=0.25),
            "bumps_12mm": random_rough(
                proportion=0.3, noise_range=(0.0, 0.012), noise_step=0.002, vertical_scale=0.001,
                horizontal_scale=0.1, downsampled_scale=0.2, border_width=0.25),
        },
        add_lights=True,
    )

    # "robot" is the name every term uses to refer to it (entity_name="robot").
    cfg.scene.entities = {"robot": get_trotter_robot_cfg()}
    # Experiment bootstrap: no supply sag while learning to walk (TROTTER_SAG=1 brings it back). The sag
    # (experiment effort) weakened the servos exactly when a leg is lifted; it was the robot's 5 A
    # adapter, not the servos. Trotter already needs ~55% of the hip servo's stall torque on one leg.
    if os.environ.get("TROTTER_SAG") != "1":
        art = cfg.scene.entities["robot"].articulation
        art.actuators = tuple(
            dataclasses.replace(a, vin_range=None, vin_drop_resistance_range=None, vin_min=None)
            for a in art.actuators
        )

    # The recipe's "terrain_scan" sensor measures the terrain shape around the
    # robot. Useless on flat ground, so remove it (and its observation below).
    cfg.scene.sensors = tuple(
        s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
    )

    # "foot_height_scan" measures how high each foot is above the ground, by
    # shooting a few rays down from points around each foot site.
    for sensor in cfg.scene.sensors:
        if sensor.name == "foot_height_scan":
            assert isinstance(sensor, TerrainHeightSensorCfg)
            sensor.frame = tuple(
                ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
            )
            # 6 rays in a 2 cm ring around each foot site (the soles are ~5x8 cm).
            sensor.pattern = RingPatternCfg.single_ring(radius=0.02, num_samples=6)

    # Contact sensors report which geoms are touching what, and how hard.
    # A ContactMatch picks geoms: `primary` = the ones we care about,
    # `secondary` = what they touch.
    feet_ground = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",  # One total force per foot.
        num_slots=1,
        track_air_time=True,  # Also tracks how long each foot is in the air.
    )
    # Anything above the knees touching the ground = the robot has fallen.
    # The lower legs are excluded on purpose: their bottom ends are only ~6 mm
    # above the soles, and with no ankle the feet tilt during normal walking,
    # so a shin brushing the floor is NOT a fall.
    body_ground = ContactSensorCfg(
        name="body_ground_touch",
        primary=ContactMatch(
            mode="geom",
            pattern=r".*_collision$",
            # Regex: the feet and every geom on the lower leg bodies.
            exclude=(*FOOT_GEOMS, r"^lower_leg_link.*"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    # The robot touching itself (in practice: one leg hitting the other).
    # "subtree" = a body and everything attached below it, so base_link's
    # subtree is the whole robot.
    self_collision = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=BASE_BODY, entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors += (feet_ground, body_ground, self_collision)

    # Simulation buffer sizes. Copied from the recipe's flat-ground robots.
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64

    ##
    # Actions: policy output -> servo targets.
    ##
    # target = default joint angle + scale * policy output (see trotter_constants).
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = TROTTER_ACTION_SCALE

    ##
    # Commands: the target velocity.
    ##
    # Every few seconds (resampling_time_range) each robot gets a new random
    # target, expressed in the robot's own frame:
    #   lin_vel_x = forward(+)/backward(-) [m/s]
    #   lin_vel_y = left(+)/right(-) [m/s]
    #   ang_vel_z = turn left(+)/right(-) [rad/s]
    # A fraction of robots get "stand still" (rel_standing_envs), so the same
    # policy also learns to stand.
    #
    # The recipe's speeds are for robots like G1 (legs ~0.8 m, up to 1 m/s).
    # Scaled down to what microduck (a similar-sized biped on mjlab 1.3.0)
    # trains with. Checkpoint 2400 already went 0.35-0.41 m/s forward when
    # commanded past its 0.3 training range. Turning: with +-0.5, ignoring a
    # turn command cost little, so turning wasn't learned (microduck: "ang
    # +-1.0 makes turning learnable"); policies have turned near 3 rad/s.
    # Fixed ranges, no widening during training (see the curriculum section).
    # +-0.7 / +-0.4 / +-3.0 (sweep of 2026-11-22) was mostly out of reach:
    # turning was ignored and the robot fell more.
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.4, 0.4)
    # TROTTER_VX_MAX widens the forward range only (backward stays -0.4), e.g. 0.6 for the speed fine-tune.
    if "TROTTER_VX_MAX" in os.environ:
        twist.ranges.lin_vel_x = (-0.4, float(os.environ["TROTTER_VX_MAX"]))
    twist.ranges.lin_vel_y = (-0.3, 0.3)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    # 30% stand-still robots (was 10%): all three runs of 2026-12-06 march in place at a
    # zero command (feet up ~40% of the time, knees +-12 deg) and barely follow commands.
    twist.rel_standing_envs = 0.3
    # Experiment bootstrap: 2% at the start, ramped to 25% by iteration 2000 (standing_envs curriculum
    # below), as microduck does. With 30% from step 0 the young policy learned standing still first and
    # it carried over to small walk commands: effort_ramp, posefix and realnoise all ended up standing
    # or shuffling (feet up < 0.125 s, so air_time never paid) while turning at ~100%.
    twist.rel_standing_envs = 0.02
    # The recipe also has "heading" mode (the command is a direction to face,
    # converted into a turn rate) and "forward only" robots (meant for stairs).
    # We want plain velocity commands, exactly like a joystick, so turn those off.
    twist.heading_command = False
    twist.ranges.heading = None  # mjlab requires this when heading mode is off.
    twist.rel_heading_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.viz.z_offset = 0.25  # Height of the command arrow above the base.
    # Turning in place: with uniform sampling only ~2% of commands are a turn
    # with (almost) no walking, and our delay-trained policies never learned
    # to turn (0 rad/s at 0.5 and 1.0 commanded). Like microduck: 15% of the
    # commands are a pure turn, 0.4-1.0 rad/s either way.
    cfg.commands["twist"] = trotter_mdp.TurnInPlaceVelocityCommandCfg(
        **{f.name: getattr(twist, f.name) for f in dataclasses.fields(twist)},
        rel_turn_in_place_envs=0.15,
    )

    ##
    # Observations: what the policy sees.
    ##
    # Two groups: "actor" = the policy (runs on the real robot), "critic" = a
    # second network used ONLY during training to judge how good a state is.
    # The critic may see things the real robot can't measure ("privileged"
    # information), because it never runs on the robot.
    #
    # The recipe's actor gets base_lin_vel (the robot's linear velocity). A
    # real IMU can't measure that, only estimate it badly, so we take it away
    # from the actor. The critic keeps it.
    del cfg.observations["actor"].terms["base_lin_vel"]
    # No terrain scan on flat ground (we removed the sensor above).
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    # The state the policy sees on the real robot is up to one policy step
    # (20 ms) old (ESP tick, USB, Python loop): 0-1 step, re-drawn every ~5 s.
    for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        obs_term = cfg.observations["actor"].terms[term]
        # Lags are in policy steps (10 ms now): 0-2 steps = 0-20 ms, re-drawn every 500 steps (5 s).
        # robust_v1: the real velocity reading is 20 ms behind the position (measured on the Pi,
        # 2026-12-22), and the policy was fragile past 20 ms of extra delay in sim: 0-40 ms
        # (velocity 20-50 ms), re-drawn every 500 steps.
        obs_term.delay_min_lag, obs_term.delay_max_lag = (2, 5) if term == "joint_vel" else (0, 4)
        obs_term.delay_update_period = 500
    # History (experiment hist10): the policy saw a single frame (27 numbers) but acts through
    # ~100 ms of servo lag and sensor delay = 10 policy steps, with nothing telling it what is
    # still on its way (mjlab's recipe is single-frame too, but gives the actor base_lin_vel).
    # Give it the last 10 readings (100 ms) of the sensors and of its own actions; the command
    # stays a single reading. Input: 24 x 10 + 3 = 243. Set per term (not on the group) because
    # export_policy.py reads each term's history_length for the robot-side layout.
    for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions"):
        cfg.observations["actor"].terms[term].history_length = 10
    # NaN readings are replaced by 0 instead of stopping the run. Twice (iterations 962 and 4502)
    # one robot's critic observation went NaN and rsl_rl aborted training; the nan_detection
    # termination below never fired, so it is a sensor reading, not the physics state.
    for group in ("actor", "critic"):
        cfg.observations[group].nan_policy = "sanitize"
    # Sensor noise sized from the real robot (experiment realnoise). The recipe's noise is ~100x what
    # Trotter's sensors show. Same policy (yawfine 7499), standing, std within 5 s:
    #   input        real    sim true   sim as seen with recipe noise
    #   gyro         0.001   0.074      0.155   (recipe +-0.2 rad/s)
    #   gravity      0.000   0.002      0.029   (+-0.05)
    #   joint_pos    0.000   0.006      0.010   (+-0.01 rad)
    #   joint_vel    0.000   0.117      0.902   (+-1.5 rad/s: the servo's speed reading is smooth)
    # The real robot stands perfectly still (actions constant); in sim the policy reacted to the
    # noise and the body really trembled (true gyro 0.074). Each robot now gets its own noise level,
    # drawn per episode between 0 and the maximum below (trotter_mdp.ScaledUniformNoiseCfg), so
    # training covers both cleaner and noisier sensors than the real ones.
    for term, amp in (("base_ang_vel", 0.01), ("projected_gravity", 0.005), ("joint_pos", 0.002),
                      ("joint_vel", 0.1)):
        cfg.observations["actor"].terms[term].noise = trotter_mdp.ScaledUniformNoiseCfg(
            noise_cfg=UniformNoiseCfg(n_min=-amp, n_max=amp))

    ##
    # Events: resets and randomization.
    ##
    # "Domain randomization": vary things that differ between simulation and
    # reality, so the policy learns to cope with a range rather than one exact
    # value.
    # Foot friction: random per robot, between 0.3 (slippery) and 1.2 (grippy).
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
    # Base center of mass: shifted a little at random (real CoM differs from CAD).
    cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)
    cfg.events["base_com"].params["ranges"] = {
        # robust_v1: +-2.5 cm (was 1.5): in sim the policy falls at +4 cm.
        0: (-0.025, 0.025),  # x [m]
        1: (-0.025, 0.025),  # y [m]
        2: (-0.025, 0.025),  # z [m]
    }
    # Link masses: each body (base and every leg link) gets its own random
    # mass, +-5% (microduck's range), inertia scaled with it (the weighed masses aren't exact,
    # and the printed parts' infill varies). pseudo_inertia rebuilds each
    # body's inertial from the defaults, CoM included, so it has to run
    # BEFORE base_com or it would undo the CoM shift: put it first.
    mass_event = EventTermCfg(
        mode="startup",
        func=envs_mdp.dr.pseudo_inertia,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
            # mass and inertia scale by exp(2 alpha): 0.95 .. 1.05
            "alpha_range": (math.log(0.95) / 2, math.log(1.05) / 2),
        },
    )
    cfg.events = {"link_mass": mass_event, **cfg.events}
    # BAM writes each robot's joint friction into the model: those fields must
    # be per-robot (this startup event makes mjlab allocate them that way).
    cfg.events["bam_init"] = EventTermCfg(func=bam_init, mode="startup")
    # Note: these "startup" events: each robot gets its random value
    # once, when training starts. That's why they can't be ramped up by a
    # curriculum (they never run again). They're mild, so it's fine.

    # Random pushes, by suddenly changing the base velocity: +-0.3 m/s forward
    # and sideways only, every 3-6 s, from the start (microduck's setting; the
    # recipe's +-0.5 m/s plus vertical and rotational pushes every 1-3 s
    # "trains a permanently nervous gait"). Before, our pushes ramped up to
    # +-0.3 in x/y/z plus rotations every 1-3 s; turning tracking halved when
    # they reached full strength (iteration 3000, runs of 2026-11-29).
    # robust_v1: much gentler (the 0.3 m/s was copied from microduck, never tuned for a 0.34 m
    # robot): +-0.1 m/s every 5-10 s.
    cfg.events["push_robot"].interval_range_s = (5.0, 10.0)
    cfg.events["push_robot"].params["velocity_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}

    ##
    # Rewards.
    ##
    # Each reward term returns a number per robot per step; it's multiplied by
    # `weight` and summed. Positive weight = encourage, negative = discourage.
    # The recipe's main terms:
    #   track_linear_velocity / track_angular_velocity (+2): match the command.
    #   upright (+1): keep the body level.
    #   pose (+1): stay close to the default pose (tight when standing, loose
    #       when walking; how loose is set per joint below).
    #   dof_pos_limits (-1): don't push joints past the soft limits.
    #   action_rate_l2 (-0.1): don't change targets abruptly (smooth motion).
    #   foot_clearance / foot_swing_height: lift feet to a target height.
    #   foot_slip: don't drag feet on the ground.
    #   soft_landing: don't stomp.

    # Velocity tracking. Each pays weight * exp(-error^2 / std^2): full reward
    # for perfect tracking, falling off as the error grows. `std` sets how
    # strict that is, and it MUST match the robot's speeds. The recipe's stds
    # (0.5 m/s, 0.71 rad/s) are sized for big robots: with them, Trotter
    # standing still while commanded 0.2 m/s still earned 85% of the reward
    # (61% for a 0.5 rad/s turn), so checkpoint 650 learned to just stand.
    # But 0.1 m/s is too strict: a 0.3 m/s error pays exp(-9) ~ 0, so the
    # reward is flat unless the robot is already nearly on target, and PPO
    # gets no hint which way to go. With the air_time reward paying for steps,
    # checkpoint 850 (commit d6d0f77) settled on marching in place (vx ~0 for
    # every command). Microduck's sqrt(0.1) = 0.32 m/s: marching in place at
    # a 0.3 m/s command still earns 41%, tracking it earns 100%. Standing
    # still no longer wins either, because air_time pays for stepping.
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
    # ...but loose alone makes small commands not worth walking for: standing
    # still at 0.1 m/s keeps 90% of it (loses only 0.2), less than walking
    # costs in action_rate/foot/knee/pose penalties. V9 checkpoint 1000 still
    # walked at 0.1-0.3 m/s and backward; by 3000, with the action_rate ramp
    # at full weight, it froze below ~0.3 m/s, right where the break-even
    # lands. A second, strict kernel (std 0.1) makes small errors matter:
    # standing at 0.1 m/s now loses 0.2 + 0.63. The loose term still gives
    # the direction from far away, so this doesn't bring back marching in
    # place (checkpoint 850).
    cfg.rewards["track_linear_velocity_fine"] = RewardTermCfg(
        func=mdp.track_linear_velocity,
        weight=1.0,
        params={**cfg.rewards["track_linear_velocity"].params, "std": 0.1},
    )
    # The angular term is exp(-(yaw error^2 + roll/pitch rates^2) / std^2):
    # turning only pays while the base isn't wobbling, which also discourages
    # jitter. At std 0.25 (checkpoint 2400) normal step wobble already killed
    # it, so turning was barely learned; splitting it into yaw-only + a calm
    # reward (commits 38afd75, 31be9b2) let the policy jitter instead. The
    # recipe's 0.71 (also microduck's) with commands up to 1.0 rad/s: ignoring
    # a 1.0 rad/s turn earns 13%, and 0.5 rad/s of wobble still keeps 61%.
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)
    # robust_v1 never walked (0.01-0.04 m/s at a 0.3 command, checkpoints 1650-6250), and the
    # numbers show why: with the instantaneous terms above, standing still earned as much as
    # hip_open's walk (5.00 vs 5.00 per step at forward 0.3), so walking was a coin flip. All
    # three tracking terms now score the velocity averaged over ~one step (0.3 s), same stds
    # and weights: see trotter_mdp.track_velocity_averaged. Offline, same two checkpoints:
    # walker vs stander 6.32 vs 5.08 at forward 0.3, 5.41 vs 4.62 at 0.4, 6.07 vs 5.59 at 0.2.
    for name, kind in (("track_linear_velocity", "linear"), ("track_linear_velocity_fine", "linear"),
                       ("track_angular_velocity", "yaw")):
        term = cfg.rewards[name]
        term.func = trotter_mdp.track_velocity_averaged
        term.params = {"kind": kind, "std": term.params["std"], "command_name": term.params["command_name"]}
    # Experiment posefix: the angular term scores yaw only (was: yaw + instantaneous roll/pitch rate).
    # Per-term rewards, walker (yawfine 7499) vs stander (effort_ramp 5250), weight 2: the wobble of
    # normal stepping cost the walker 0.8-1.0 per step here (fwd 0.2: 1.19 vs 1.96), as much as
    # air_time pays it (1.2), so standing out-scored walking on every walk command (fwd 0.2: 6.13 vs
    # 6.60, fwd 0.4: 5.18 vs 5.57). Yaw only: 6.94 vs 6.68 at fwd 0.2, 7.09 vs 6.65 at left 0.2, 5.32
    # vs 5.52 at fwd 0.4 (this walker only reaches 0.24 there), with servo_effort at its full -10.
    # Wobble is still costed by upright (2.0) and body_ang_vel.
    # Strict turning term (experiment yawfine), like track_linear_velocity_fine for speed. ppo10ms
    # checkpoint 7450 steps and follows commands but doesn't hold its heading: on a pure forward
    # command each robot drifts its own way, 73-82 deg on average in 10 s (up to 229), covering
    # 1.8 m of 4 m in a straight line. With the loose term alone (std 0.71 rad/s) a drift of
    # 0.15 rad/s costs 4%; here (std 0.2, yaw rate averaged over 0.3 s, no wobble in it) it costs 43%.
    cfg.rewards["track_angular_velocity_fine"] = RewardTermCfg(
        func=trotter_mdp.track_velocity_averaged,
        weight=1.0,
        # tau 2 s (was the 0.3 s of the speed terms): Trotter has no hip yaw joint, so every step twists
        # the body left/right, once per stride (~0.5 s). Averaged over 0.3 s that twist counted as
        # turning: bootstrap 4800 at forward 0.2 earned 0.55 here vs 0.97 standing (0.4 per step for
        # standing still), and the 0.3 s fine-tune fell to 33% of the command at 0.2. Over 2 s the
        # twist cancels and only real drift costs: 0.89 at forward 0.2, 0.72 at 0.4.
        params={"kind": "yaw", "std": 0.2, "command_name": "twist", "tau": 2.0},
    )
    # Experiment bootstrap: strict yaw is a fine-tuning term (yawfine was a fine-tune of ppo10ms 5000);
    # from scratch, a stander earns it fully on walk commands while a learner's heading drift loses
    # ~0.4 per step. Off unless TROTTER_YAWFINE=1.
    if os.environ.get("TROTTER_YAWFINE") != "1":
        cfg.rewards.pop("track_angular_velocity_fine")

    # Upright: stronger and stricter than the recipe (1.0, std^2 0.2), as in
    # microduck: a 4 deg lean then costs ~0.19 per step instead of ~0.05, so
    # the body stays level instead of leaning into a shuffle.
    cfg.rewards["upright"].params["asset_cfg"].body_names = (BASE_BODY,)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    # Pose reward: allowed deviation (std, in rad) from the default pose.
    # Bigger = more freedom for that joint.
    # Weight halved (recipe: 1.0): at full weight, the pose reward pays almost
    # as much as tracking for simply not moving, which helped the policy settle
    # on standing still.
    cfg.rewards["pose"].weight = 0.5
    cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
    # The pose reward is exp(-mean(error^2 / std^2)) over all joints, so the
    # stds decide which way of stepping is "cheap". With the old values
    # (thigh 0.3, hip roll 0.15, knee 0.35) a proper 5 cm step (thigh -30,
    # knee -60 deg) cost 0.43 per step, while swinging a straight leg 9 deg
    # outward cost only 0.08. Checkpoint 3350 learned exactly that: the hip
    # swung out 5-9 deg (up to 14) in every swing, knees nearly straight, a
    # stiff "broken leg" walk with ~2 cm steps. Now the knee and thigh are
    # free to bend (the high step costs 0.13) and hip roll is tight (the
    # outward swing costs 0.24), so lifting with the knee is the cheap way.
    cfg.rewards["pose"].params["std_walking"] = {
        r"joint_thigh_.*": 0.6,  # hip pitch: legs swing a lot when walking
        r"joint_hip_.*": 0.08,  # hip roll: small sway only, no swinging out
        r"joint_knee_.*": 1.0,  # knee: bends a lot to lift the foot
    }
    # Sidestepping and turning (there is no hip yaw joint) need hip roll: a 5 cm sideways
    # step is ~15 deg. With the tight 0.08 above, 10 deg of roll costs 0.4 per step
    # (80% of the pose reward) exactly when the command asks for it. For commands
    # with a sideways part or a turn, trotter_mdp.trotter_posture uses 0.3 rad
    # (17 deg) for hip roll instead; plain forward/backward walking keeps 0.08, so the
    # outward-swinging "broken leg" walk stays discouraged.
    cfg.rewards["pose"].func = trotter_mdp.trotter_posture
    # Experiment posefix: which tolerances apply is decided by |cmd_xy| + |yaw cmd| against
    # walking_threshold, mjlab default 0.5 (sized for big robots). Our commands go up to 0.4 m/s
    # forward and 0.3 sideways, so EVERY plain walk command counted as "standing" (std 0.05 rad =
    # 3 deg on all joints: a 10 deg knee bend already loses 87% of the pose reward, a real step all
    # of it), while most turn commands (up to 1.0 rad/s) got the loose walking stds. effort_ramp
    # checkpoints 2000 and 5250 show exactly that: turning 97-101% of the command, forward /
    # backward / sideways 0-4%. 0.05 = only (near-)zero commands are "standing".
    cfg.rewards["pose"].params["walking_threshold"] = 0.05
    cfg.rewards["pose"].params["std_walking_lateral"] = {
        r"joint_thigh_.*": 0.6,
        r"joint_hip_.*": 0.3,
        r"joint_knee_.*": 1.0,
    }
    # "Running" kicks in above 1.5 m/s, which Trotter won't reach. It still has
    # to be set; use slightly looser values.
    cfg.rewards["pose"].params["std_running"] = {
        r"joint_thigh_.*": 0.8,
        r"joint_hip_.*": 0.12,
        r"joint_knee_.*": 1.2,
    }

    # Penalize the base spinning/wobbling (helps a biped stay calm).
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (BASE_BODY,)
    cfg.rewards["body_ang_vel"].weight = -0.05

    # Feet: how high to lift each foot during a step, measured at the foot
    # site (sole center). The recipe's 10 cm is for G1-sized legs. With the
    # crouched V9 leg (home: knee 1.2 cm ahead of the hip-foot line) the
    # human-way knee lifts the sole 3.1 cm at 40 deg and 5.7 cm at 60 deg of
    # bend (the bird way only 1.4 / 3.2 cm), foot kept under the hip. 5 cm is
    # a clear, natural step at ~55 deg, below the +67.5 deg knee limit.
    for name in ("foot_clearance", "foot_swing_height"):
        cfg.rewards[name].params["target_height"] = 0.05
    # The two terms work differently:
    #   foot_clearance: while a foot moves, cost = |height - target| * foot
    #       speed. Trotter's feet move slowly, so this stays small by nature.
    #   foot_swing_height: at each landing, cost = (peak height / target - 1)^2,
    #       e.g. a 2.5 cm step costs 0.25, a shuffle (no lift) costs 1.0.
    # The recipe's swing weight (-0.25) is tuned for big robots; at that weight
    # a shuffle costs Trotter almost nothing next to the tracking rewards.
    # -1.0 makes real steps clearly worth it (-3.0 and a 7 cm target made no
    # difference in the 2026-11-22 sweep). Both terms are only active when
    # moving is commanded, and the tracking rewards mean standing still to
    # avoid them costs far more.
    cfg.rewards["foot_swing_height"].weight = -1.0
    for name in ("foot_clearance", "foot_slip"):
        cfg.rewards[name].params["asset_cfg"].site_names = FOOT_SITES

    # Legs hitting each other.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        # Counts contacts above 2 N (the recipe's 10 N is for 30 kg robots).
        params={"sensor_name": self_collision.name, "force_threshold": 2.0},
    )

    # Air time: +1 per step for each foot that's been in the air between
    # 0.125 and 0.4 s, i.e. a reward for real steps. This is the main gait
    # shaper in microduck (weight 3.0, window 0.125-0.3 s). It pays every
    # step the foot is up inside the window, so longer steps earn more, up to
    # the maximum. With microduck's 0.3 s max our feet stayed up ~0.27 s:
    # right at the cap. Max 0.4 s (sweep of 2026-11-22: 0.4 / 0.5 / 0.6) gave
    # the steadiest gait by 10k iterations: ~0.37 s steps, 2.5 steps/s, 4-5 cm
    # lift. The 0.125 s minimum must stay reachable: at 0.2 or
    # 0.3 s, young policies (~0.1 s steps) never earned anything from it and
    # settled into fast hopping. Only active when moving is
    # commanded. Uses the grounded variant: nothing while both feet are in
    # the air, so hopping doesn't pay double.
    # Scaled by progress along the command (trotter_mdp.feet_air_time_progress):
    # the 2026-12-06 runs marched in place because stepping paid more than
    # tracking (air_time 1.37 vs linear tracking 0.78 per episode) and needed no
    # motion. Now marching earns 25%, moving at the commanded speed earns 100%.
    cfg.rewards["air_time"].func = trotter_mdp.feet_air_time_progress
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["threshold_min"] = 0.125
    cfg.rewards["air_time"].params["threshold_max"] = 0.4
    cfg.rewards["air_time"].params["command_threshold"] = 0.01

    # Recipe term we don't use: angular_momentum needs a sensor we don't have.
    cfg.rewards.pop("angular_momentum")

    ##
    # Terminations: when an episode ends early.
    ##
    # From the recipe: "time_out" (20 s episode) and "fell_over" (body tilted
    # more than 70 deg). We add: anything above the knees touching the ground.
    cfg.terminations["illegal_contact"] = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_name": body_ground.name, "force_threshold": 1.0},
    )
    # (robust_v1: the tiles have edges again, so the recipe's out_of_terrain_bounds stays.)
    # robust_v1: a robot whose physics state goes NaN is reset instead of crashing the whole run
    # (2026-12-22: one of 8192 robots made the critic observations NaN at iteration 962 and
    # rsl_rl stopped training).
    cfg.terminations["nan_detection"] = TerminationTermCfg(func=mdp.nan_detection, time_out=False)

    ##
    # Curriculum.
    ##
    # Keep the soles flat on the ground in stance (see trotter_mdp.foot_flat).
    # Checkpoint 2750 stood on the outer edges at ~12 deg: 2 x 0.043 x 5 =
    # 0.43 per step, about a fifth of what tracking pays.
    cfg.rewards["foot_flat"] = RewardTermCfg(
        func=trotter_mdp.foot_flat,
        weight=-5.0,
        params={"sensor_name": feet_ground.name, "foot_geoms": FOOT_GEOMS},
    )

    # Keep a torque reserve (experiment effort, see trotter_mdp.servo_effort): torque above 60%
    # of stall costs, and the term logs servo effort and current to W&B.
    # Weight -2 changed nothing in 1700 iterations (effort_over_80 0.47 -> 0.47, the penalty was
    # ~3% of the reward): now -10. TROTTER_EFFORT_WEIGHT overrides it for weight tests.
    cfg.rewards["servo_effort"] = RewardTermCfg(
        func=trotter_mdp.servo_effort,
        weight=float(os.environ.get("TROTTER_EFFORT_WEIGHT", "-10.0")),
        # Margin 0.6 taxed walking itself (single support alone needs ~55% of the hip servo's
        # stall torque): benchmarked 2026-12-24, weights -10 / -30 / -45 bought their lower effort
        # by not walking (forward 0.4: 61% / 11% / 0% of the command, yawfine 7499: 79%), while
        # the training curves (air time, tracking) looked unchanged. TROTTER_EFFORT_MARGIN
        # overrides it, e.g. 0.8 = only near-saturation costs.
        params={"margin": float(os.environ.get("TROTTER_EFFORT_MARGIN", "0.6"))},
    )

    # Don't march in place at a zero command (see trotter_mdp.standing_joint_motion).
    # Marching policies cost 14-19 here; at -0.03 that is 0.4-0.55 per step, about a
    # fifth of what tracking pays (the same scale as foot_flat).
    cfg.rewards["standing_joint_motion"] = RewardTermCfg(
        func=trotter_mdp.standing_joint_motion,
        weight=-0.03,
        params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",))},
    )

    # A curriculum changes the task during training, from easy to hard.
    # One PPO iteration = 48 env steps (rl_cfg.py num_steps_per_env; 24 before the ppo10ms
    # experiment), so "step": 500 * 48 = iteration 500.
    # The recipe's two curricula don't fit: one raises the command speed up to
    # 3 m/s, the other makes rough terrain harder (we're on flat ground).
    # No speed curriculum: the command ranges set above stay fixed. Widening
    # them mid-run made tracking worse at every stage, and the policy never
    # recovered (best run so far: tracking peaked at 1500, dropped after the
    # widening at 2000, falls jumped after the one at 4000).
    cfg.curriculum.pop("command_vel")
    # Experiment bootstrap: stand-still robots 2% -> 25% by iteration 2000 (microduck's schedule, in
    # our 48-step iterations). See twist.rel_standing_envs above.
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=trotter_mdp.standing_envs_curriculum,
        params={"command_name": "twist", "stages": [
            {"step": 0, "rel_standing_envs": 0.02},
            {"step": 500 * 48, "rel_standing_envs": 0.05},
            {"step": 750 * 48, "rel_standing_envs": 0.1},
            {"step": 1000 * 48, "rel_standing_envs": 0.15},
            {"step": 1500 * 48, "rel_standing_envs": 0.2},
            {"step": 2000 * 48, "rel_standing_envs": 0.25},
        ]},
    )
    cfg.curriculum.pop("terrain_levels")

    # Smoothness: raise the action_rate_l2 penalty step by step (recipe: -0.1).
    # Policies so far chattered (actions flipping every step, ~20% of the
    # time at the torque limit), which would cook the real servos. Starting
    # strong instead makes a fresh policy afraid to move at all, so it ramps:
    # walking is learned first, smoothness is squeezed in after. Same ramp as
    # microduck (-1.0 by iteration 1500). Counted from the start of the run
    # (on --agent.resume the counter restarts at 0, so the ramp restarts too).
    cfg.curriculum["action_rate_ramp"] = CurriculumTermCfg(
        func=mdp.reward_curriculum,
        params={
            "reward_name": "action_rate_l2",
            "stages": [
                {"step": 0, "weight": -0.1},
                {"step": 500 * 48, "weight": -0.3},
                {"step": 1000 * 48, "weight": -0.6},
                {"step": 1500 * 48, "weight": -1.0},
            ],
        },
    )

    # Experiment recipe (TROTTER_SHAPING=old restores the previous terms): gait-shaping terms back to
    # mjlab's recipe / microduck. Most were added while the sensor noise was ~100x the real robot's, to
    # fight jitter, standing still or marching in place. The robot-size settings (command ranges, 5 cm
    # foot target, tracking stds, upright 2.0, turn-in-place, history, delays, noise) stay.
    if os.environ.get("TROTTER_SHAPING") != "old":
        # Tracking: instantaneous recipe terms (the 0.3 s average is shorter than a ~0.5 s stride).
        cfg.rewards["track_linear_velocity"].func = mdp.track_linear_velocity
        cfg.rewards["track_linear_velocity"].params = {"command_name": "twist", "std": math.sqrt(0.1)}
        cfg.rewards["track_angular_velocity"].func = mdp.track_angular_velocity
        cfg.rewards["track_angular_velocity"].params = {"command_name": "twist", "std": math.sqrt(0.5)}
        for name in ("track_linear_velocity_fine", "track_angular_velocity_fine", "foot_flat",
                     "standing_joint_motion"):
            cfg.rewards.pop(name, None)
        # Pose: recipe function and weight 1.0 (microduck too); one set of walking stds for every
        # direction (no tight hip roll for forward walking).
        pose = cfg.rewards["pose"]
        pose.func = mdp.variable_posture
        pose.weight = 1.0
        loose = {r"joint_thigh_.*": 0.6, r"joint_hip_.*": 0.3, r"joint_knee_.*": 1.0}
        pose.params = {
            "asset_cfg": pose.params["asset_cfg"], "command_name": "twist",
            "std_standing": {".*": 0.05}, "std_walking": loose, "std_running": loose,
            "walking_threshold": 0.05, "running_threshold": 1.5,
        }
        # Air time: plain recipe function (no scaling by progress along the command), microduck's
        # weight 3 and 0.125 s minimum, our 0.4 s maximum.
        cfg.rewards["air_time"].func = mdp.feet_air_time
        cfg.rewards["air_time"].params = {
            "sensor_name": feet_ground.name, "threshold_min": 0.125, "threshold_max": 0.4,
            "command_name": "twist", "command_threshold": 0.01,
        }
        # Foot height at landing: recipe weight.
        cfg.rewards["foot_swing_height"].weight = -0.25

    # Fine-tunes (TROTTER_FINETUNE=1): a resumed run restarts the step counter, so every curriculum
    # would start over (2% standing robots, action_rate -0.1). Use the final values instead.
    if os.environ.get("TROTTER_FINETUNE") == "1":
        cfg.curriculum.pop("action_rate_ramp")
        cfg.curriculum.pop("standing_envs")
        cfg.rewards["action_rate_l2"].weight = -1.0
        cfg.commands["twist"].rel_standing_envs = 0.25

    # Torque reserve from the start (experiment effort_ramp): the servo_effort penalty grows while
    # the gait is still forming, instead of being added to a finished walker. Fine-tuning yawfine
    # 7499 with it (2026-12-24, weights -2 .. -90) only ever traded walking for torque: a settled
    # policy (action noise ~0.1) explores nothing but its own gait. Skipped when
    # TROTTER_EFFORT_WEIGHT fixes the weight (fine-tunes).
    # Experiment bootstrap: off while learning to walk (TROTTER_EFFORT_RAMP=1 brings the ramp back);
    # servo_effort then keeps a negligible weight (-1e-4) only so its W&B metrics are still logged
    # (mjlab skips weight-0 terms entirely).
    if os.environ.get("TROTTER_EFFORT_RAMP") != "1" and "TROTTER_EFFORT_WEIGHT" not in os.environ:
        cfg.rewards["servo_effort"].weight = -1e-4
    elif "TROTTER_EFFORT_WEIGHT" not in os.environ:
        cfg.curriculum["servo_effort_ramp"] = CurriculumTermCfg(
            func=mdp.reward_curriculum,
            params={
                "reward_name": "servo_effort",
                "stages": [
                    # Experiment realnoise: capped at -2 (was -5 at 3000, -10 at 4500). Fine-tuning
                    # yawfine 7499 at -10 cut forward 0.2 to 27% of the command; -2 left it walking.
                    {"step": 0, "weight": -0.5},
                    {"step": 1500 * 48, "weight": -1.0},
                    {"step": 3000 * 48, "weight": -2.0},
                ],
            },
        )

    ##
    # Viewer.
    ##
    cfg.viewer.body_name = BASE_BODY  # The camera follows this body.
    cfg.viewer.distance = 1.0

    # The TROTTER_VARIANT experiments (delay curricula, history, no gyro,
    # big sensor noise) are gone; tag variants-2026-11-29 has them (needed
    # to play checkpoints from 2026-11-28/29).
    if os.environ.get("TROTTER_VARIANT"):
        raise ValueError("TROTTER_VARIANT experiments were removed: check out tag variants-2026-11-29")

    ##
    # Play mode (watching a trained policy).
    ##
    if play:
        cfg.episode_length_s = int(1e9)  # Effectively no time limit.
        cfg.observations["actor"].enable_corruption = False  # No sensor noise.
        cfg.events.pop("push_robot")  # You can push it yourself in the viewer.
        cfg.curriculum = {}  # Nothing to ramp up (and push_robot is gone).
        # No resets when it falls, tips or gets lifted: when watching, you
        # decide when to reset (Enter in the viewer). Training needs them.
        cfg.terminations.pop("fell_over")
        cfg.terminations.pop("illegal_contact")

    return cfg
