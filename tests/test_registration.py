# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import robot_skill_lab.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "RobotSkillLab-Balance-Cartpole": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "robot_skill_lab.tasks.balance.config.cartpole.env_cfg:BalanceEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Balance-Cartpole-Direct": {
            "entry_point": "robot_skill_lab.tasks.balance_direct.config.cartpole.env:BalanceEnv",
            "env_cfg_entry_point": "robot_skill_lab.tasks.balance_direct.config.cartpole.env_cfg:BalanceEnvCfg",
            "default_agent": "rsl_rl",
        },
        "RobotSkillLab-Balance-Marl-Cartpole-Direct": {
            "entry_point": "robot_skill_lab.tasks.balance_marl_direct.config.cartpole.env:BalanceMarlEnv",
            "env_cfg_entry_point": (
                "robot_skill_lab.tasks.balance_marl_direct.config.cartpole.env_cfg:",
                "BalanceMarlEnvCfg",
            ),
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
