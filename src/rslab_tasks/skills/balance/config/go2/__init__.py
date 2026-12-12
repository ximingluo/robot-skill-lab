# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registrations."""

import gymnasium as gym

gym.register(
    id="RobotSkillLab-FrontBalance-UnitreeGo2",
    entry_point="rslab_tasks.skills.balance.balance_env:BalanceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.front_balance_env_cfg:UnitreeGo2FrontBalanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:UnitreeGo2FrontBalancePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="RobotSkillLab-RearBalance-UnitreeGo2",
    entry_point="rslab_tasks.skills.balance.balance_env:BalanceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rear_balance_env_cfg:UnitreeGo2RearBalanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:UnitreeGo2RearBalancePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
