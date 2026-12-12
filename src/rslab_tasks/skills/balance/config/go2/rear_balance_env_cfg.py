# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rear-foot balance using the front-foot balance baseline."""

import math

from isaaclab.utils import configclass

from .front_balance_env_cfg import UnitreeGo2FrontBalanceEnvCfg


@configclass
class UnitreeGo2RearBalanceEnvCfg(UnitreeGo2FrontBalanceEnvCfg):
    """Go2 balance environment configuration."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.balance.support_front = False
        self.commands.balance.pitch = math.radians(70.0)
        self.commands.balance.rel_standing_envs = 0.0
        self.commands.balance.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.balance.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.balance.ranges.ang_vel_z = (0.0, 0.0)
