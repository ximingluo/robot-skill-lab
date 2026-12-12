# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a single Unitree Go2 frontflip on flat ground."""

from isaaclab.utils import configclass

from .sideflip_env_cfg import UnitreeGo2SideFlipEnvCfg


@configclass
class UnitreeGo2FrontFlipEnvCfg(UnitreeGo2SideFlipEnvCfg):
    """One frontflip followed by an upright landing."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.flip.axes = ((0.0, 1.0),)
        self.rewards.takeoff_height_exp.params["target_height"] = 0.75
        self.rewards.takeoff_height_exp.params["std"] = 0.5
