# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared PPO settings for Go2 terrain-encoder comparisons."""

from isaaclab.utils import configclass

from .rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg


@configclass
class UnitreeGo2VisionPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        # Keep only shared encoder arguments here so changing type needs no cleanup
        # of arguments specific to another architecture. Constructors supply defaults.
        self.actor.input_branches = {
            "terrain": {"type": "ame", "obs_group": "terrain", "output_dim": 64},
        }
