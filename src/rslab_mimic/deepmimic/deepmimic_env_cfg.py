# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# SPDX-License-Identifier: Apache-2.0
#
# Modified from MimicKit (https://github.com/xbpeng/MimicKit).

"""Configuration for the Direct DeepMimic environment."""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

##
# Scene definition
##


@configclass
class DeepMimicSceneCfg(InteractiveSceneCfg):
    # robot
    robot: ArticulationCfg = MISSING
    """Robot articulation at ``{ENV_REGEX_NS}/Robot``, with contact sensors enabled."""

    # ground
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        collision_group=-1,
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # sensors
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.0)

    # lights
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


##
# Environment configuration
##


@configclass
class DeepMimicEnvCfg(DirectRLEnvCfg):
    """MimicKit tracking parameters with Isaac Lab scene and simulation configuration.

    The simulation articulation and reference skeleton must describe the same
    robot, using one-DoF joints and fixed bodies. Motion coordinates are joint
    angles, not three Euler hinges substituted for a spherical joint.
    """

    # env
    episode_length_s = 10.0
    decimation = 4

    # simulation
    sim = sim_utils.SimulationCfg(dt=0.005, render_interval=decimation, use_newton_actuators=False)

    # scene
    scene: DeepMimicSceneCfg = DeepMimicSceneCfg(num_envs=4096, env_spacing=5.0, replicate_physics=True)

    # spaces
    # Action and observation dimensions are filled by the environment.
    action_space = 0
    observation_space = 0
    state_space = 0

    # reference motion
    char_file: str = MISSING
    """Reference skeleton USD file, matching the motion's body and DoF order."""

    motion_file: str = MISSING
    """MimicKit motion ``.pkl`` file or weighted motion dataset ``.yaml`` file."""

    joint_names: list[str] | None = None
    """Simulation joint names in motion DoF order. None uses the reference skeleton's joint names."""

    body_names: list[str] | None = None
    """Simulation body names in reference skeleton order, root first. None uses the skeleton's names."""

    key_bodies: list[str] = []
    """Reference skeleton body names used for key-position observations and rewards."""

    # actions
    zero_center_action: bool = False
    """Center position-action bounds at zero instead of the midpoint of joint limits."""

    # observations
    global_obs: bool = True
    """Express orientations and velocities in the world frame instead of a heading-local frame."""

    root_height_obs: bool = True
    """Include root height in the observation and track it in the reward."""

    enable_phase_obs: bool = True
    """Include the current reference motion phase in the policy observation."""

    num_phase_encoding: int = 0
    """Number of sinusoidal frequency pairs appended to the scalar motion phase."""

    enable_tar_obs: bool = False
    """Include future reference poses. Combined with global_obs, enables global root tracking."""

    tar_obs_steps: list[int] = [1]
    """Future reference offsets in control steps (each lasting ``decimation * sim.dt`` seconds)."""

    # rewards
    joint_err_w: list[float] | None = None
    """Pose-error weights per non-root reference body, including fixed bodies. None gives unit weights."""

    reward_pose_w: float = 0.5
    """Weight of the joint rotation tracking reward."""

    reward_vel_w: float = 0.1
    """Weight of the joint velocity tracking reward."""

    reward_root_pose_w: float = 0.15
    """Weight of the root position and orientation tracking reward."""

    reward_root_vel_w: float = 0.1
    """Weight of the root linear and angular velocity tracking reward."""

    reward_key_pos_w: float = 0.15
    """Weight of the key-body position tracking reward."""

    reward_pose_scale: float = 0.25
    """Exponential penalty scale for squared joint rotation errors."""

    reward_vel_scale: float = 0.01
    """Exponential penalty scale for squared joint velocity errors."""

    reward_root_pose_scale: float = 5.0
    """Exponential penalty scale for root position and orientation errors."""

    reward_root_vel_scale: float = 1.0
    """Exponential penalty scale for root linear and angular velocity errors."""

    reward_key_pos_scale: float = 10.0
    """Exponential penalty scale for squared key-body position errors."""

    # terminations
    enable_early_termination: bool = True
    """Terminate on disallowed contacts or excessive pose error."""

    contact_bodies: list[str] = []
    """Reference skeleton bodies allowed to contact the ground. Empty disables contact termination."""

    pose_termination: bool = True
    """Terminate when a body position deviates from the reference beyond pose_termination_dist."""

    pose_termination_dist: float = 0.5
    """Maximum body position error in meters before pose termination."""

    # reset
    rand_reset: bool = True
    """Sample a random reference time at reset; False starts at the beginning of the sampled clip."""

    # logging
    log_tracking_error: bool = False
    """Log mean root, body and velocity tracking errors each control step."""

    def __post_init__(self):
        # Explicit PD gains for arms and low-inertia fingers.
        self.scene.robot.actuators["arms"].stiffness = {
            ".*_shoulder_.*": 40.0,
            ".*_elbow_.*": 40.0,
            ".*_(zero|one|two|three|four|five|six)_joint": 4.0,
        }
        self.scene.robot.actuators["arms"].damping = {
            ".*_shoulder_.*": 1.0,
            ".*_elbow_.*": 1.0,
            ".*_(zero|one|two|three|four|five|six)_joint": 0.1,
        }
