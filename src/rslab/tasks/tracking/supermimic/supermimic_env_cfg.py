# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native manager-based task composition for SuperMimic."""

from dataclasses import MISSING

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as lab_mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import DomeLightCfg, GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from rslab_mimic.supermimic.mdp import observations, rewards, terminations
from rslab_mimic.supermimic.mdp.commands import MotionCommandCfg
from rslab_mimic.supermimic.mdp.events import randomize_domain_parameters


@configclass
class SuperMimicSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())
    robot: ArticulationCfg = MISSING
    light = AssetBaseCfg(prim_path="/World/light", spawn=DomeLightCfg(intensity=2000.0))


@configclass
class ObservationsCfg:
    @configclass
    class ActorCfg(ObservationGroupCfg):
        projected_gravity = ObservationTermCfg(func=lab_mdp.projected_gravity)
        base_ang_vel = ObservationTermCfg(func=lab_mdp.base_ang_vel)
        joint_pos = ObservationTermCfg(func=observations.joint_pos_rel)
        joint_vel = ObservationTermCfg(func=lab_mdp.joint_vel_rel)
        actions = ObservationTermCfg(func=lab_mdp.last_action)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class FullStateCfg(ObservationGroupCfg):
        state = ObservationTermCfg(func=observations.full_state, params={"representation": "gencoord"})
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class GoalCfg(ObservationGroupCfg):
        command = ObservationTermCfg(func=observations.motion_command_window)
        motion_anchor_pos_b = ObservationTermCfg(func=observations.motion_anchor_pos_b)
        motion_anchor_ori_b = ObservationTermCfg(func=observations.motion_anchor_ori_b)
        enable_corruption = False
        concatenate_terms = True

    @configclass
    class DomainParamsCfg(ObservationGroupCfg):
        parameters = ObservationTermCfg(func=observations.domain_params)
        enable_corruption = False
        concatenate_terms = True

    actor = ActorCfg()
    full_state = FullStateCfg()
    goal = GoalCfg()
    domain_params = DomainParamsCfg()


@configclass
class ActionsCfg:
    joint_pos = lab_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True
    )


@configclass
class CommandsCfg:
    motion = MotionCommandCfg(
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
    )


@configclass
class EventsCfg:
    domain_randomization = EventTermCfg(
        func=randomize_domain_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll_link"]),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "com_body_name": "torso_link",
            "com_range": (0.025, 0.05, 0.05),
            "encoder_bias_range": (-0.01, 0.01),
        },
    )


@configclass
class RewardsCfg:
    motion_tracking = RewardTermCfg(func=rewards.motion_tracking, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=lab_mdp.time_out, time_out=True)
    motion_end = TerminationTermCfg(func=terminations.motion_end, time_out=True)
    anchor_pos = TerminationTermCfg(func=terminations.bad_anchor_pos_z_only, params={"threshold": 0.25})
    anchor_ori = TerminationTermCfg(func=terminations.bad_anchor_ori, params={"threshold": 0.8})


@configclass
class SuperMimicEnvCfg(ManagerBasedRLEnvCfg):
    scene = SuperMimicSceneCfg(num_envs=4096, env_spacing=3.0)
    observations = ObservationsCfg()
    actions = ActionsCfg()
    commands = CommandsCfg()
    events = EventsCfg()
    rewards = RewardsCfg()
    terminations = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(nconmax=128, njmax=1024, iterations=12))

    def play_mode(self) -> None:
        """Replay reference motions from their start without reset perturbations."""
        super().play_mode()
        self.commands.motion.sampling_mode = "start"
        self.commands.motion.pose_range = {}
        self.commands.motion.velocity_range = {}
        self.commands.motion.joint_position_range = (0.0, 0.0)
