# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared model building blocks and auxiliary-network interface."""

import copy
import math

import torch
from rsl_rl.modules import MLP
from torch import nn


class HistorySelector(nn.Module):
    """Select recent frames without maintaining a second history buffer."""

    def __init__(self, input_shape, history_length):
        super().__init__()
        self.frame_dim = input_shape[-1]
        self.num_frames = input_shape[0] if len(input_shape) == 2 else 1
        self.history_length = history_length if len(input_shape) == 2 else 1
        self.input_dim = math.prod(input_shape)
        self.output_dim = self.history_length * self.frame_dim

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Isaac Lab stores oldest -> newest. Reconstruct that layout for both
        # training tensors [batch, time, features] and flattened export inputs.
        history = observations.reshape(-1, self.num_frames, self.frame_dim)
        return history[:, -self.history_length :, :].flatten(1)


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
        self.history_selector = HistorySelector(obs[self.input_group].shape[1:], cfg["history_length"])
        self.input_dim = self.history_selector.output_dim
        self.target_dim = obs[self.target_group].shape[-1]

    def forward(self, obs):
        """Estimate features from preprocessed, deployable observation groups."""
        inputs = self.history_selector(obs[self.input_group])
        return self.estimator(inputs)

    def get_policy_features(self, obs):
        # Stop-gradient separates PPO from supervised estimation. The prediction still
        # conditions the policy, but PPO cannot change the estimator to improve reward.
        return self(obs).detach()

    def update_normalization(self, obs):
        """Update input statistics for networks that normalize observations."""
        pass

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


class TCNEncoder(nn.Module):
    """Encode history with a fixed per-frame MLP and three temporal convolutions."""

    def __init__(self, frame_dim, history_length, latent_dim):
        super().__init__()
        self.frame_dim = frame_dim
        self.history_length = history_length
        self.frame_encoder = MLP(frame_dim, 32, [128], "elu")

        # Three valid convolutions (kernel 3, stride 1) reduce time by six frames:
        # the shared 8-frame history becomes 8 -> 6 -> 4 -> 2.
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3),
            nn.ELU(),
        )
        self.projection = nn.Linear(32 * (history_length - 6), latent_dim)

    def forward(self, inputs):
        frames = inputs.reshape(-1, self.history_length, self.frame_dim)
        features = self.frame_encoder(frames).transpose(1, 2)
        latent = self.projection(self.temporal_encoder(features).flatten(1))
        return nn.functional.normalize(latent, dim=-1)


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
        self.estimator = self._build_estimator(cfg)

    def _build_estimator(self, cfg):
        return LatentEncoder(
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
