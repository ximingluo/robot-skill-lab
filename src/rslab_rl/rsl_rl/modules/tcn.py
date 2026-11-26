# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Temporal convolutional encoding."""

from rsl_rl.modules import MLP
from torch import nn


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
