# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree Go2W velocity-tracking environment on rough terrain."""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rslab.assets.robots.unitree import UNITREE_GO2W_CFG

from ... import mdp
from ...velocity_env_cfg import (
    ActionsCfg,
    CurriculumCfg,
    EstimationObservationsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)


def leg_joint_pos() -> ObsTerm:
    """Exclude continuous wheel angles from posture observations."""
    return ObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
        noise=Unoise(n_min=-0.01, n_max=0.01),
    )


@configclass
class UnitreeGo2WObservationsCfg(EstimationObservationsCfg):
    policy: EstimationObservationsCfg.PolicyCfg = EstimationObservationsCfg.PolicyCfg(joint_pos=leg_joint_pos())
    critic: EstimationObservationsCfg.CriticCfg = EstimationObservationsCfg.CriticCfg(joint_pos=leg_joint_pos())


@configclass
class UnitreeGo2WActionsCfg(ActionsCfg):
    """Position targets for the legs and angular velocity targets for the wheels."""

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[".*_foot_joint"], scale=10.0, use_default_offset=False
    )


@configclass
class UnitreeGo2WRewards(RewardsCfg):
    """Reward terms for the Unitree Go2W velocity-tracking environment."""

    alive = RewTerm(func=mdp.is_alive, weight=0.5)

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
class UnitreeGo2WCurriculumCfg(CurriculumCfg):
    """Curriculum terms for the Unitree Go2W velocity-tracking environment."""

    ang_vel_xy_l2_weight = CurrTerm(
        func=mdp.modify_reward_weight_half_life,
        params={
            "term_name": "ang_vel_xy_l2",
            "half_life_iterations": 500,
        },
    )

    joint_pos_penalty_weight = CurrTerm(
        func=mdp.modify_reward_weight_half_life,
        params={
            "term_name": "joint_pos_penalty",
            "half_life_iterations": 500,
        },
    )


@configclass
class UnitreeGo2WRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for the Unitree Go2W velocity-tracking environment on rough terrain."""

    observations: UnitreeGo2WObservationsCfg = UnitreeGo2WObservationsCfg()
    actions: UnitreeGo2WActionsCfg = UnitreeGo2WActionsCfg()
    rewards: UnitreeGo2WRewards = UnitreeGo2WRewards()
    curriculum: UnitreeGo2WCurriculumCfg = UnitreeGo2WCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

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
        # rewards
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.undesired_contacts = None
        self.rewards.dof_torques_l2.weight = -0.0001
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 0.75
        self.rewards.dof_acc_l2.weight = -1.25e-7
        self.rewards.dof_acc_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        )
        # Keep the Go2 action-rate penalty as an initial tuning value.
        self.rewards.action_rate_l2.weight = -0.005
        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"
