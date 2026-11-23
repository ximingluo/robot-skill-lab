# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared model building blocks and auxiliary-network interface."""

import copy

from rsl_rl.modules import MLP
from torch import nn


class BaseNetwork(nn.Module):
    """Common feature and training hooks; forward() predicts from observable inputs."""

    # Networks without routing state leave the rollout observation schema unchanged.
    mask_key = None

    def __init__(self, obs, cfg, target_group_key):
        super().__init__()
        # target_group_key names the config field, not the observation group itself:
        # explicit estimation uses target_group; latent distillation uses privileged_group.
        self.cfg = copy.deepcopy(cfg)
        self.input_group = cfg["input_group"]
        self.target_group = cfg[target_group_key]

        # Observation groups define the network dimensions directly.
        self.input_dim = obs[self.input_group].shape[-1]
        self.target_dim = obs[self.target_group].shape[-1]

    def forward(self, obs):
        """Estimate features from preprocessed, deployable observation groups."""
        inputs = obs[self.input_group]
        return self.estimator(inputs)

    def get_policy_features(self, obs):
        # Stop-gradient separates PPO from supervised estimation. The prediction still
        # conditions the policy, but PPO cannot change the estimator to improve reward.
        return self(obs).detach()

    def configure_rollout(self, num_envs, device):
        """Override for networks that need environment-specific routing state."""
        pass

    def set_iteration(self, iteration):
        """Override for networks with an iteration-dependent input schedule."""
        pass

    def prepare_observations(self, obs):
        """Use observations unchanged unless a network adds rollout metadata."""
        return obs

    def process_advantages(self, advantages):
        """Override for networks that reweight policy advantages by environment group."""
        pass

    def select_training_observations(self, obs):
        """Use all rollout samples unless a network selects a supervised subset."""
        return obs


class LatentEncoder(nn.Module):
    """MLP encoder with optional L2 normalization of each latent vector."""

    def __init__(self, input_dim, latent_dim, hidden_dims, activation, normalize):
        super().__init__()
        self.mlp = MLP(input_dim, latent_dim, hidden_dims, activation)
        self.normalize = normalize

    def forward(self, inputs):
        latent = self.mlp(inputs)

        # Normalize over features, independently for each sample (unit hypersphere).
        if self.normalize:
            latent = nn.functional.normalize(latent, dim=-1)
        return latent


class TeacherStudentNetwork(BaseNetwork):
    """Two independent encoders with a common output space; no training schedule."""

    def __init__(self, obs, cfg):
        super().__init__(obs, cfg, "privileged_group")
        self.output_dim = cfg["latent_dim"]

        # Privileged encoder (teacher) and history estimator (student) do not share
        # parameters. Their equal output dimensions allow latent-space distillation.
        # Attribute names remain encoder/estimator to preserve checkpoint weight keys.
        self.encoder = LatentEncoder(
            self.target_dim,
            self.output_dim,
            cfg["encoder_hidden_dims"],
            cfg["activation"],
            cfg["normalize_latent"],
        )
        self.estimator = LatentEncoder(
            self.input_dim,
            self.output_dim,
            cfg["estimator_hidden_dims"],
            cfg["activation"],
            cfg["normalize_latent"],
        )

    def encode_privileged(self, obs):
        privileged_inputs = obs[self.target_group]
        return self.encoder(privileged_inputs)

    def compute_loss(self, obs):
        prediction = self(obs)

        # The teacher is the regression target, not a second model to fit with this loss.
        # Detach its output so supervision cannot pull both encoders toward an arbitrary
        # common value. Teacher parameters are updated only through the PPO feature path.
        target = self.encode_privileged(obs).detach()
        return nn.functional.mse_loss(prediction, target)
