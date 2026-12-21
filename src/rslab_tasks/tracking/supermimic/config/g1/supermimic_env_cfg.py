# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""G1 tracking task with the upstream SuperMimic actuator tuning."""

import math

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from rslab.assets import RSLAB_ASSETS_DIR

from ...supermimic_env_cfg import SuperMimicEnvCfg

# Reflected rotor inertia, torque and velocity limits from mjlab's G1 constants.
# The two-stage gearbox reflects each rotor by its remaining transmission ratio.
ARMATURE_5020 = 0.139e-4 * ((1 + 46 / 18) * (1 + 56 / 16)) ** 2 + 0.017e-4 * (1 + 56 / 16) ** 2 + 0.169e-4
ARMATURE_7520_14 = 0.489e-4 * (4.5 * (1 + 48 / 22)) ** 2 + 0.098e-4 * (1 + 48 / 22) ** 2 + 0.533e-4
ARMATURE_7520_22 = 0.489e-4 * (4.5 * 5) ** 2 + 0.109e-4 * 5**2 + 0.738e-4
ARMATURE_4010 = 0.068e-4 * (5 * 5) ** 2
NATURAL_FREQUENCY = 10 * 2 * math.pi
DAMPING_RATIO = 2.0


def _actuator(joints, armature, effort, velocity):
    return ImplicitActuatorCfg(
        joint_names_expr=joints,
        armature=armature,
        stiffness=armature * NATURAL_FREQUENCY**2,
        damping=2 * DAMPING_RATIO * armature * NATURAL_FREQUENCY,
        joint_effort_limit=effort,
        joint_velocity_limit=velocity,
    )


@configclass
class G1SuperMimicEnvCfg(SuperMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=UsdFileCfg(usd_path=str(RSLAB_ASSETS_DIR / "robots/g1/usd/g1.usda")),
            soft_joint_pos_limit_factor=0.9,
        )
        self.scene.robot.init_state = ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.76),
            joint_pos={
                ".*_hip_pitch_joint": -0.312,
                ".*_knee_joint": 0.669,
                ".*_ankle_pitch_joint": -0.363,
                ".*_elbow_joint": 0.6,
                "left_shoulder_roll_joint": 0.2,
                "right_shoulder_roll_joint": -0.2,
                ".*_shoulder_pitch_joint": 0.2,
            },
            joint_vel={".*": 0.0},
        )
        self.scene.robot.actuators = {
            "arms": _actuator(
                [".*_elbow_joint", ".*_shoulder_.*_joint", ".*_wrist_roll_joint"], ARMATURE_5020, 25.0, 37.0
            ),
            "hip_pitch_yaw": _actuator(
                [".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"], ARMATURE_7520_14, 88.0, 32.0
            ),
            "hip_roll_knee": _actuator([".*_hip_roll_joint", ".*_knee_joint"], ARMATURE_7520_22, 139.0, 20.0),
            "wrists": _actuator([".*_wrist_pitch_joint", ".*_wrist_yaw_joint"], ARMATURE_4010, 5.0, 22.0),
            "ankles_waist": _actuator(
                [".*_ankle_.*_joint", "waist_pitch_joint", "waist_roll_joint"], 2 * ARMATURE_5020, 50.0, 37.0
            ),
        }
        self.actions.joint_pos.scale = {
            pattern: 0.25 * actuator.joint_effort_limit / actuator.stiffness
            for actuator in self.scene.robot.actuators.values()
            for pattern in actuator.joint_names_expr
        }
        self.commands.motion.motion_file = str(RSLAB_ASSETS_DIR / "data/g1/database/loco_walk.npz")
        self.commands.motion.anchor_body_name = "pelvis"
        self.commands.motion.body_names = (
            "pelvis",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_link",
            "left_shoulder_roll_link",
            "left_elbow_link",
            "left_wrist_yaw_link",
            "right_shoulder_roll_link",
            "right_elbow_link",
            "right_wrist_yaw_link",
        )


@configclass
class G1SuperMimicMaxCoordEnvCfg(G1SuperMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.full_state.state.params["representation"] = "maxcoord"
