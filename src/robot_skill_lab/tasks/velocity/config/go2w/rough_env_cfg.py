# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree Go2W velocity-tracking environment on rough terrain."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from robot_skill_lab.assets.robots.unitree import UNITREE_GO2W_CFG

from ... import mdp
from ...velocity_env_cfg import ActionsCfg, LocomotionVelocityRoughEnvCfg, RewardsCfg

# Initial base-height target copied from Go2; tune it with the wheel-leg posture.
_GO2W_STANDING_HEIGHT = 0.4


@configclass
class UnitreeGo2WActionsCfg(ActionsCfg):
    """Position targets for the legs and angular velocity targets for the wheels."""

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[".*_foot_joint"], scale=10.0, use_default_offset=False
    )


@configclass
class UnitreeGo2WRewards(RewardsCfg):
    """Reward terms for the Unitree Go2W velocity-tracking environment."""

    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=0.0,
        params={"target_height": _GO2W_STANDING_HEIGHT},
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-9,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_foot_joint"])},
    )

    joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )


@configclass
class UnitreeGo2WRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for the Unitree Go2W velocity-tracking environment on rough terrain."""

    actions: UnitreeGo2WActionsCfg = UnitreeGo2WActionsCfg()
    rewards: UnitreeGo2WRewards = UnitreeGo2WRewards()

    def __post_init__(self):
        super().__post_init__()

        # simulation
        # execute the DC motor actuators through the backend-native path
        self.sim.use_newton_actuators = True
        # scene
        self.scene.robot = replace(UNITREE_GO2W_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base"
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        # scale down the terrains because the robot is small
        terrains = self.scene.terrain.terrain_generator.sub_terrains
        terrains["boxes"].grid_height_range = (0.025, 0.1)
        terrains["random_rough"].noise_range = (0.01, 0.06)
        terrains["random_rough"].noise_step = 0.01
        terrains["pyramid_stairs"].step_height_range = (0.025, 0.12)
        terrains["pyramid_stairs_inv"].step_height_range = (0.025, 0.12)
        # actions
        self.actions.joint_pos.scale = 0.25
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        # observations: continuous wheel angles are not posture coordinates.
        self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        )
        # rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -0.0002
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        )
        # base_height_l2: rough terrain, adjust target height using the height-scanner rays.
        self.rewards.base_height_l2.weight = -30.0
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        # Keep the Go2 action-rate penalty as an initial tuning value.
        self.rewards.action_rate_l2.weight = -0.005
        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"
