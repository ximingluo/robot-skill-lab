# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared PPO settings for Go2 terrain-encoder comparisons."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg


@configclass
class CriticCfg(RslRlMLPModelCfg):
    class_name = "rslab_rl.rsl_rl.models.critic:Critic"
    encoder_output_dim: int = 64


@configclass
class UnitreeGo2VisionPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    critic = CriticCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )

    def __post_init__(self):
        super().__post_init__()
        # Shared 16-head attention needs smaller mini-batches on 24 GB GPUs.
        self.algorithm.num_mini_batches = 8
        # Keep only shared encoder arguments here so changing type needs no cleanup
        # of arguments specific to another architecture. Constructors supply defaults.
        self.actor.input_branches = {
            "terrain": {"type": "ame", "obs_group": "terrain", "output_dim": 64},
        }
