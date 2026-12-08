# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import rslab.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "RobotSkillLab-Velocity-Flat-UnitreeGo2": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.go2.flat_env_cfg:UnitreeGo2FlatEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Rough-UnitreeGo2": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.go2.rough_env_cfg:UnitreeGo2RoughEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Flat-G1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.g1.flat_env_cfg:G1FlatEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Rough-G1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.g1.rough_env_cfg:G1RoughEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Flat-UnitreeGo2W": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.go2w.flat_env_cfg:UnitreeGo2WFlatEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Rough-UnitreeGo2W": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.go2w.rough_env_cfg:UnitreeGo2WRoughEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Flat-AnymalC": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.anymal_c.flat_env_cfg:AnymalCFlatEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Velocity-Rough-AnymalC": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "rslab.tasks.velocity.config.anymal_c.rough_env_cfg:AnymalCRoughEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for representation, cfg_class in (("GenCoord", "G1SuperMimicEnvCfg"), ("MaxCoord", "G1SuperMimicMaxCoordEnvCfg")):
        expected[f"RobotSkillLab-SuperMimic-{representation}-G1"] = {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": (f"rslab.tasks.tracking.supermimic.config.g1.supermimic_env_cfg:{cfg_class}"),
        }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
