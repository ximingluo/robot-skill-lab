# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MLP latent encoding."""

from rsl_rl.modules import MLP
from torch import nn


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
