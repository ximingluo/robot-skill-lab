# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2W pit-climbing baseline adapted from the M01 pit task."""

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass, replace

from rslab.assets.robots.unitree import GO2W_CFG
from rslab.envs.skills_env_cfg import (
    ActionsCfg,
    CommandsCfg,
    CurriculumCfg,
    EventsCfg,
    ObservationsCfg,
    RewardsCfg,
    SkillsSceneCfg,
    TerminationsCfg,
)

from ... import mdp
from ...climb_env_cfg import ClimbEnvCfg


def foot_scanner(leg):
    # Newton's default ray caster also hits the wheel above the terrain.
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/Geometry/base/{leg}_hip/{leg}_thigh/{leg}_calf/{leg}_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="world",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class ClimbSceneCfg(SkillsSceneCfg):
    """Scene for the climb baseline."""

    terrain = replace(
        SkillsSceneCfg().terrain,
        terrain_type="generator",
        max_init_terrain_level=5,
        terrain_generator=terrain_gen.TerrainGeneratorCfg(
            curriculum=True,
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=20,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.125),
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.125, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
                ),
                "pits": terrain_gen.MeshPitTerrainCfg(
                    proportion=0.75, pit_depth_range=(0.05, 1.5), platform_width=4.0, double_pit=False
                ),
            },
        ),
    )

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    foot_scanner_FL = foot_scanner("FL")
    foot_scanner_FR = foot_scanner("FR")
    foot_scanner_RL = foot_scanner("RL")
    foot_scanner_RR = foot_scanner("RR")


@configclass
class ClimbCommandsCfg(CommandsCfg):
    """Commands for the climb baseline."""

    base_velocity = mdp.ClimbVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 10.0),
        heading_command=True,
        heading_control_stiffness=0.5,
        rel_standing_envs=0.05,
        rel_heading_envs=1.0,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-3.14, 3.14)
        ),
    )


@configclass
class ClimbActionsCfg(ActionsCfg):
    """Actions for the climb baseline."""

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=[".*_foot_joint"], scale=10.0, use_default_offset=False
    )


@configclass
class ClimbObservationsCfg(ObservationsCfg):
    """Observations for the climb baseline."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Observations available to the policy."""

        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    @configclass
    class CriticCfg(PolicyCfg):
        """Policy observations augmented with privileged task state."""

        height_scan = ObsTerm(
            func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-2.0, 2.0)
        )
        climb_progress = ObsTerm(func=mdp.climb_progress)

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ClimbEventsCfg(EventsCfg):
    """Events for the climb baseline."""

    assistance = EventTerm(
        func=mdp.assist_climb,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"iteration": 500},
    )


@configclass
class ClimbRewardsCfg(RewardsCfg):
    """Rewards for the climb baseline."""

    # -- task rewards
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    feet_progress = RewTerm(func=mdp.feet_progress, weight=5.0)
    climb_success = RewTerm(func=mdp.climb_success, weight=1.0)
    heading_l2 = RewTerm(func=mdp.heading_l2, weight=-0.1)
    assistance_cost = RewTerm(func=mdp.assistance_cost, weight=-1.0)

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.5}
    )

    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.025)
    joint_deviation_thigh_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_thigh_joint")},
    )
    joint_deviation_calf_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_calf_joint")},
    )
    # pace_energy = RewTerm(
    #     func=mdp.pace_energy,
    #     weight=-1.6e-4,
    #     # Approximate all motors using the hip speed and torque limits until measured losses are available.
    #     params={"copper_loss_coeff": 30.1 / 23.7, "regen_efficiency": 0.15},
    # )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.5e-9,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint")},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*_foot$).*"), "threshold": 1.0},
    )


@configclass
class ClimbTerminationsCfg(TerminationsCfg):
    """Terminations for the climb baseline."""

    base_contact = None
    base_flipped = DoneTerm(func=mdp.base_flipped)
    terrain_out_of_bounds = DoneTerm(func=mdp.terrain_out_of_bounds, params={"distance_buffer": 3.0})


@configclass
class ClimbCurriculumCfg(CurriculumCfg):
    """Curriculum for the climb baseline."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels)
    pit_terrain_levels = CurrTerm(func=mdp.pit_terrain_levels)


@configclass
class Go2WClimbEnvCfg(ClimbEnvCfg):
    """Go2W climb environment configuration."""

    feet_body_names: list[str] = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    foot_scanners: tuple[str, ...] = ("foot_scanner_FL", "foot_scanner_FR", "foot_scanner_RL", "foot_scanner_RR")
    wheel_radius: float = 0.086

    scene: ClimbSceneCfg = ClimbSceneCfg(num_envs=4096, env_spacing=3.0)
    actions: ClimbActionsCfg = ClimbActionsCfg()
    commands: ClimbCommandsCfg = ClimbCommandsCfg()
    observations: ClimbObservationsCfg = ClimbObservationsCfg()
    events: ClimbEventsCfg = ClimbEventsCfg()
    rewards: ClimbRewardsCfg = ClimbRewardsCfg()
    terminations: ClimbTerminationsCfg = ClimbTerminationsCfg()
    curriculum: ClimbCurriculumCfg = ClimbCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # scene
        self.scene.robot = replace(GO2W_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.actuators["wheels"].armature = 0.01
        self.episode_length_s = 10.0
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        for name in self.foot_scanners:
            getattr(self.scene, name).update_period = self.sim.dt * self.decimation
        # actions
        self.actions.joint_pos.joint_names = [".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]
        self.actions.joint_pos.scale = 0.25
        # observations
        self.observations.policy.base_lin_vel = None
        self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.actions.joint_pos.joint_names
        )
        self.observations.critic.joint_pos.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.actions.joint_pos.joint_names
        )
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.critic.joint_vel.scale = 0.05
        # reset
        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
        self.events.add_base_mass = None
        self.events.base_com = None
        # rewards
        self.rewards.joint_deviation_l1.weight = -0.1
        self.rewards.joint_deviation_l1.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")}
        self.rewards.dof_torques_l2.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.actions.joint_pos.joint_names)
        }
        self.rewards.dof_torques_l2.weight = -1e-7
        self.rewards.dof_acc_l2.func = mdp.joint_acc_l2
        self.rewards.dof_acc_l2.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.actions.joint_pos.joint_names)
        }
        self.rewards.dof_acc_l2.weight = -1e-7
        self.rewards.dof_pos_limits.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.actions.joint_pos.joint_names)
        }
        self.rewards.dof_pos_limits.weight = -2.0

    def play_mode(self):
        super().play_mode()
        self.events.assistance = None
        self.curriculum.terrain_levels = None
        self.curriculum.pit_terrain_levels = None
        self.scene.terrain.max_init_terrain_level = None
