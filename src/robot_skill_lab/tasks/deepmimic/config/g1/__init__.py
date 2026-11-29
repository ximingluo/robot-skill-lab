# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 reference-motion tracking."""

import gymnasium as gym

from . import agents

gym.register(
    id="RobotSkillLab-DeepMimic-G1",
    entry_point="robot_skill_lab.tasks.deepmimic.deepmimic_env:DeepMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.loco_env_cfg:G1LocoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1LocoPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
