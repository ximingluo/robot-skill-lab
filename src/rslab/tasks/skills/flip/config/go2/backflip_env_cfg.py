# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a single Unitree Go2 backflip on flat ground."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ... import mdp
from .sideflip_env_cfg import UnitreeGo2SideFlipEnvCfg


@configclass
class UnitreeGo2BackFlipEnvCfg(UnitreeGo2SideFlipEnvCfg):
    """One backflip followed by an upright landing."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.flip.axes = ((0.0, -1.0),)
        self.rewards.takeoff_height_exp.params["target_height"] = 0.75
        self.rewards.takeoff_height_exp.params["std"] = 0.5
        self.rewards.ang_vel_orthogonal_l2.func = mdp.ang_vel_orthogonal_world_l2
        self.rewards.ang_vel_orthogonal_l2.params = {"axis_w": (0.0, -1.0, 0.0)}
        self.rewards.air_ang_vel_l1 = RewTerm(
            func=mdp.air_ang_vel_l1,
            weight=2.0,
            params={"axis_w": (0.0, -1.0, 0.0), "max_ang_vel": 20.0, "command_name": "flip"},
        )
