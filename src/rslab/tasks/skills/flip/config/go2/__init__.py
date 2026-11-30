# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 flip environments."""

import gymnasium as gym

from . import agents

gym.register(
    id="RobotSkillLab-SideFlip-UnitreeGo2",
    entry_point="rslab.tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.sideflip_env_cfg:UnitreeGo2SideFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2SideFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="RobotSkillLab-FrontFlip-UnitreeGo2",
    entry_point="rslab.tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.frontflip_env_cfg:UnitreeGo2FrontFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FrontFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)


gym.register(
    id="RobotSkillLab-BackFlip-UnitreeGo2",
    entry_point="rslab.tasks.skills.flip.flip_env:FlipEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.backflip_env_cfg:UnitreeGo2BackFlipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2BackFlipPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
