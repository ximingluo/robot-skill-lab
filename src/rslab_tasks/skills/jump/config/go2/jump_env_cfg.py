# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal Go2 jump baseline."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from rslab.assets.robots.unitree import UNITREE_GO2_CFG
from rslab.envs.skills_env_cfg import CommandsCfg, EventsCfg, ObservationsCfg, RewardsCfg

from ... import mdp
from ...jump_env_cfg import JumpEnvCfg


@configclass
class JumpCommandsCfg(CommandsCfg):
    """Commands for the jump baseline."""

    jump = mdp.JumpCommandCfg(resampling_time_range=(100.0, 100.0), rel_standing_envs=0.0)


@configclass
class JumpObservationsCfg(ObservationsCfg):
    """Observations for the jump baseline."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Observations available to the policy."""

        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "jump"})

    @configclass
    class CriticCfg(PolicyCfg):
        """Policy observations augmented with privileged task state."""

        jump_progress = ObsTerm(func=mdp.jump_progress)
        assistance_state = ObsTerm(func=mdp.assistance_state)

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class JumpEventsCfg(EventsCfg):
    """Events for the jump baseline."""

    assistance = EventTerm(func=mdp.assist_jump, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class JumpRewardsCfg(RewardsCfg):
    """Rewards for the jump baseline."""

    # -- task rewards
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    jump_height_exp = RewTerm(func=mdp.jump_height_exp, weight=1.5, params={"std": 0.25})
    landing_position_exp = RewTerm(func=mdp.landing_position_exp, weight=1.5, params={"std": 0.5})
    yaw_rotation_exp = RewTerm(func=mdp.yaw_rotation_exp, weight=0.2, params={"std": 0.25})
    jump_success = RewTerm(func=mdp.jump_success, weight=0.5)
    # -- penalties
    # max_feet_contact_force = RewTerm(func=mdp.max_feet_contact_force, weight=-0.01)
    # joint_deviation_thigh_l1 = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.1,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint")},
    # )
    # joint_deviation_calf_l1 = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.01,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint")},
    # )
    assistance_cost = RewTerm(func=mdp.assistance_cost, weight=-0.5)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(thigh|calf)"), "threshold": 1.0},
    )


@configclass
class UnitreeGo2JumpEnvCfg(JumpEnvCfg):
    """Go2 jump environment configuration."""

    feet_body_names: list[str] = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

    commands: JumpCommandsCfg = JumpCommandsCfg()
    observations: JumpObservationsCfg = JumpObservationsCfg()
    events: JumpEventsCfg = JumpEventsCfg()
    rewards: JumpRewardsCfg = JumpRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # scene
        self.scene.robot = replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 5.0
        # observations
        self.observations.policy.base_lin_vel = None
        # reset
        self.events.reset_base.params["pose_range"] = {}
        self.events.add_base_mass = None
        self.events.base_com = None
        # rewards
        self.rewards.joint_deviation_l1.weight = -0.1
        self.rewards.joint_deviation_l1.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")}
        self.rewards.dof_pos_limits.weight = -0.1
        self.rewards.dof_acc_l2.func = mdp.joint_acc_l2
        self.rewards.dof_acc_l2.weight = -5e-8

    def play_mode(self):
        super().play_mode()
        self.events.assistance = None
