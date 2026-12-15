# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 flip environments."""

import gymnasium as gym

from . import agents

gym.register(
    id="RobotSkillLab-SideFlip-Go2",
    entry_point="rslab_tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sideflip_env_cfg:Go2SideFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2SideFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="RobotSkillLab-FrontFlip-Go2",
    entry_point="rslab_tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.frontflip_env_cfg:Go2FrontFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2FrontFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="RobotSkillLab-BackFlip-Go2",
    entry_point="rslab_tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.backflip_env_cfg:Go2BackFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2BackFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
