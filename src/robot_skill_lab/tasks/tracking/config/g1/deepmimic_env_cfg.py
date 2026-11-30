# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DeepMimic configuration for the Unitree G1 asset."""

from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from robot_skill_lab.assets import ROBOT_SKILL_LAB_ASSETS_DIR
from robot_skill_lab.assets.robots.unitree import G1_CFG
from rslab_mimic.deepmimic.deepmimic_env_cfg import DeepMimicEnvCfg, DeepMimicSceneCfg


@configclass
class G1SceneCfg(DeepMimicSceneCfg):
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class G1DeepMimicEnvCfg(DeepMimicEnvCfg):
    # scene
    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=5.0, replicate_physics=True)

    # reference motion
    motion_file = str(ROBOT_SKILL_LAB_ASSETS_DIR / "g1/dataset/loco_walk.pkl")
    key_bodies = ["left_ankle_roll_link", "right_ankle_roll_link", "head_link", "left_palm_link", "right_palm_link"]

    # actions
    zero_center_action = True

    # observations
    enable_phase_obs = False
    enable_tar_obs = True
    num_phase_encoding = 4
    tar_obs_steps = [1, 2, 3]

    # terminations
    pose_termination_dist = 1.0
    contact_bodies = [
        "left_knee_link",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "right_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ]

    def __post_init__(self):
        super().__post_init__()
        # Full G1 collision geometry needs larger contact and constraint buffers.
        self.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(nconmax=128, njmax=1024, iterations=100))
        self.char_file = retrieve_file_path(self.scene.robot.spawn.usd_path)
