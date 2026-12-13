# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Minimal Go2 balance baseline."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from rslab.assets.robots.unitree import UNITREE_GO2_CFG
from rslab.envs.skills_env_cfg import CommandsCfg, EventsCfg, ObservationsCfg, RewardsCfg

from ... import mdp
from ...balance_env_cfg import BalanceEnvCfg


@configclass
class BalanceCommandsCfg(CommandsCfg):
    """Commands for the balance baseline."""

    balance = mdp.BalanceCommandCfg(
        asset_name="robot",
        resampling_time_range=(100.0, 100.0),
        pitch=math.radians(90.0),
        rel_standing_envs=0.05,
        ranges=mdp.BalanceCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


@configclass
class BalanceObservationsCfg(ObservationsCfg):
    """Observations for the balance baseline."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Observations available to the policy."""

        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "balance"})

    @configclass
    class CriticCfg(PolicyCfg):
        """Policy observations augmented with privileged task state."""

        balance_progress = ObsTerm(func=mdp.balance_progress)
        assistance_state = ObsTerm(func=mdp.assistance_state)

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class BalanceEventsCfg(EventsCfg):
    """Events for the balance baseline."""

    assistance = EventTerm(func=mdp.assist_balance, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class BalanceRewardsCfg(RewardsCfg):
    """Rewards for the balance baseline."""

    # -- task rewards
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "balance", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=0.5, params={"command_name": "balance", "std": 0.5}
    )
    track_orientation_exp = RewTerm(func=mdp.track_orientation_exp, weight=2.5, params={"std": 0.5})
    track_base_height_exp = RewTerm(
        func=mdp.track_base_height_exp,
        weight=1.5,
        params={"standing_height": 0.32, "biped_height": 0.4, "std": 0.25},
    )
    balance_success = RewTerm(func=mdp.balance_success, weight=0.5)
    # feet_contact = RewTerm(func=mdp.feet_contact, weight=1.0)

    # -- penalties
    assistance_cost = RewTerm(func=mdp.assistance_cost, weight=-0.5)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(thigh|calf)"), "threshold": 1.0},
    )


@configclass
class UnitreeGo2FrontBalanceEnvCfg(BalanceEnvCfg):
    """Go2 balance environment configuration."""

    feet_body_names: list[str] = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]

    commands: BalanceCommandsCfg = BalanceCommandsCfg()
    observations: BalanceObservationsCfg = BalanceObservationsCfg()
    events: BalanceEventsCfg = BalanceEventsCfg()
    rewards: BalanceRewardsCfg = BalanceRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # scene
        self.scene.robot = replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 10.0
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
