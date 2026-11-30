# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a single Unitree Go2 backflip on flat ground."""

from isaaclab.utils import configclass

from .sideflip_env_cfg import UnitreeGo2SideFlipEnvCfg


@configclass
class UnitreeGo2BackFlipEnvCfg(UnitreeGo2SideFlipEnvCfg):
    """One backflip followed by an upright landing."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.flip.axes = ((0.0, -1.0),)
