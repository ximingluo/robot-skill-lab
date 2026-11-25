# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit state estimation, independent of other auxiliary networks."""

from torch import nn

from .base import MLP, BaseNetwork


class CSE(BaseNetwork):
    """Regress explicit simulator states from observable history."""

    def __init__(self, obs, cfg):
        super().__init__(obs, cfg, "target_group")
        self.output_dim = self.target_dim
        self.estimator = MLP(self.input_dim, self.output_dim, cfg["hidden_dims"], activation=cfg["activation"])

    def compute_loss(self, obs):
        prediction = self(obs)
        target = obs[self.target_group].detach()
        return nn.functional.mse_loss(prediction, target)
