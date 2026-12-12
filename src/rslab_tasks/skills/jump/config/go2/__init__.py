# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registrations."""

import gymnasium as gym

gym.register(
    id="RobotSkillLab-Jump-UnitreeGo2",
    entry_point="rslab_tasks.skills.jump.jump_env:JumpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump_env_cfg:UnitreeGo2JumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:UnitreeGo2JumpPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
