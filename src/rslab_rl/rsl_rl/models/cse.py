# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit state estimation, independent of other auxiliary networks."""

from collections import OrderedDict

import torch
from torch import nn

from .base import BaseNetwork


class CSE(BaseNetwork):
    """Regress explicit simulator states from observable history."""

    def __init__(self, obs, cfg):
        from rsl_rl.modules import MLP, EmpiricalNormalization

        super().__init__(obs, cfg)
        self.target_group = cfg["target_group"]
        self.output_dim = obs[self.target_group].shape[-1]
        self.obs_normalization = cfg["obs_normalization"]
        normalizer = EmpiricalNormalization(self.input_dim) if self.obs_normalization else nn.Identity()
        # Keep preprocessing inside the estimator so checkpointing and policy export
        # carry the same running statistics as training. Targets stay in physical units.
        self.estimator = nn.Sequential(
            OrderedDict(
                normalizer=normalizer,
                mlp=MLP(self.input_dim, self.output_dim, cfg["hidden_dims"], activation=cfg["activation"]),
            )
        )

    @torch.no_grad()
    def update_normalization(self, obs):
        if self.obs_normalization:
            self.estimator.normalizer.update(self.history_selector(obs[self.input_group]))

    def compute_loss(self, obs):
        prediction = self(obs)
        target = obs[self.target_group].detach()
        return nn.functional.mse_loss(prediction, target)
