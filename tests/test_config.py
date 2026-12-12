# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve registered task and runner configurations without launching a simulator."""

import gymnasium as gym
import pytest
from gymnasium.envs.registration import load_env_creator

from isaaclab_tasks.utils.hydra import resolve_task_config

import rslab.tasks  # noqa: F401  # Register tasks before pytest collects task IDs from Gym.
from rslab.assets import RSLAB_ASSETS_DIR


@pytest.mark.unit
@pytest.mark.parametrize("task_id", sorted(name for name in gym.registry if name.startswith("RobotSkillLab-")))
def test_task_config(task_id, monkeypatch):
    """Verify that Isaac Lab can resolve a registered task with each of its runners.

    Check that the environment entry point is callable and that any declared default
    agent has a matching runner. Validate the environment configuration for each
    runner and require a positive training iteration count. This catches broken
    imports and missing configuration values before simulator startup.
    """
    spec = gym.spec(task_id)
    assert callable(load_env_creator(spec.entry_point))

    # DeepMimic downloads the skeleton during configuration. Exercise asset loading in the rollout instead.
    if task_id == "RobotSkillLab-DeepMimic-G1":
        from rslab.tasks.tracking.deepmimic.config.g1 import deepmimic_env_cfg

        monkeypatch.setattr(deepmimic_env_cfg, "retrieve_file_path", lambda path: path)

    # A task can register multiple runners, including variants such as PPO with symmetry.
    runner_keys = [key for key in spec.kwargs if key.endswith("_cfg_entry_point") and key != "env_cfg_entry_point"]
    assert runner_keys
    if "default_agent" in spec.kwargs:
        assert f"{spec.kwargs['default_agent']}_cfg_entry_point" in runner_keys

    for key in runner_keys:
        # Pass empty overrides so Hydra ignores pytest's command-line arguments.
        env_cfg, runner_cfg = resolve_task_config(task_id, key, overrides=())
        if key == "supermimic_cfg_entry_point":
            env_cfg.commands.motion.motion_file = str(RSLAB_ASSETS_DIR / "data/g1/database/lafan_run1_subject5")
        env_cfg.validate()
        assert runner_cfg.max_iterations > 0, key
