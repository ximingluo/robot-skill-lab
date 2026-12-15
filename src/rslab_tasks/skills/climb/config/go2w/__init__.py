# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registrations."""

import gymnasium as gym

gym.register(
    id="RobotSkillLab-Climb-Go2W",
    entry_point="rslab_tasks.skills.climb.climb_env:ClimbEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.climb_env_cfg:Go2WClimbEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:Go2WClimbPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
