# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a single Unitree Go2 sideflip on flat ground."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rslab.assets.robots.unitree import UNITREE_GO2_CFG
from rslab.envs.skills_env_cfg import (
    CommandsCfg,
    EventsCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)

from ... import mdp
from ...flip_env_cfg import FlipEnvCfg


@configclass
class SideFlipCommandsCfg(CommandsCfg):
    flip = mdp.FlipCommandCfg(
        resampling_time_range=(10.0, 10.0),
        trigger_time_range=(0.0, 0.5),
        axes=((1.0, 0.0), (-1.0, 0.0)),
        target_angle=2.0 * 3.14,
    )


@configclass
class SideFlipObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObsGroup):
        # observation terms (order preserved)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        flip_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "flip"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        flip_progress = ObsTerm(func=mdp.flip_progress)
        assistance_state = ObsTerm(func=mdp.assistance_state)

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class SideFlipEventsCfg(EventsCfg):
    # -- assistance
    assist_flip = EventTerm(
        func=mdp.assist_flip,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "target_height": 0.8,
            "command_name": "flip",
            "delay": 0.2,
            "probability": 0.2,
            "iteration": 500,
        },
    )


@configclass
class SideFlipRewardsCfg(RewardsCfg):
    # -- task rewards
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    rotation_progress = RewTerm(func=mdp.rotation_progress, weight=2.5, params={"command_name": "flip"})
    takeoff_height_exp = RewTerm(
        func=mdp.takeoff_height_exp,
        weight=1.5,
        params={"target_height": 0.5, "std": 0.25, "command_name": "flip"},
    )
    flip_success = RewTerm(
        func=mdp.flip_success,
        weight=0.5,
        params={
            "command_name": "flip",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "angle_threshold": 0.25,
        },
    )
    # -- penalties
    flat_orientation_l2 = RewTerm(func=mdp.landing_orientation_l2, weight=-0.1)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!base$)(?!.*foot$).*"),
            "threshold": 1.0,
        },
    )
    assistance_cost = RewTerm(func=mdp.assistance_cost, weight=-0.5)
    ang_vel_orthogonal_l2 = RewTerm(func=mdp.ang_vel_orthogonal_l2, weight=-0.1, params={"command_name": "flip"})


@configclass
class UnitreeGo2SideFlipEnvCfg(FlipEnvCfg):
    """One body-X revolution in a randomly commanded direction followed by an upright landing."""

    feet_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot")

    commands: SideFlipCommandsCfg = SideFlipCommandsCfg()
    observations: SideFlipObservationsCfg = SideFlipObservationsCfg()
    events: SideFlipEventsCfg = SideFlipEventsCfg()
    rewards: SideFlipRewardsCfg = SideFlipRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # scene
        self.scene.robot = replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.episode_length_s = 5.0
        self.actions.joint_pos.scale = 0.5
        # reset
        self.events.reset_base.params["pose_range"] = {}
        self.events.add_base_mass = None
        self.events.base_com = None
        # rewards
        self.rewards.dof_pos_limits.weight = -0.1
        self.rewards.dof_acc_l2.weight = -5e-8
        self.rewards.dof_acc_l2.params = {"asset_cfg": SceneEntityCfg("robot")}
        self.rewards.joint_deviation_l1.weight = -0.1
        self.rewards.joint_deviation_l1.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")}
        # terminations
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"

    def play_mode(self) -> None:
        super().play_mode()
        self.events.assist_flip = None
