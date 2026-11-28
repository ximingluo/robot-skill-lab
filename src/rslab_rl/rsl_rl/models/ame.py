# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-conditioned attention over local terrain features."""

import torch
from rsl_rl.utils import resolve_nn_activation
from torch import nn


class AMEEncoder(nn.Module):
    """Encode an XY-height grid using proprioception as the attention query."""

    def __init__(self, proprio_dim, output_dim=64, embed_dim=64, num_heads=16, activation="elu"):
        super().__init__()
        # Preserve one token per map cell, without downsampling footholds.
        self.local_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            resolve_nn_activation(activation),
            nn.Conv2d(16, embed_dim - 3, kernel_size=5, padding=2),
            resolve_nn_activation(activation),
        )
        self.query_projection = nn.Linear(proprio_dim, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.output_projection = nn.Linear(embed_dim, output_dim) if output_dim != embed_dim else nn.Identity()

    def _encode_map(self, terrain: torch.Tensor) -> torch.Tensor:
        heights = terrain[..., 2].unsqueeze(1)
        local_features = self.local_encoder(heights).permute(0, 2, 3, 1)
        # Match AME's 61 + 3 token structure. The height coordinate is centered
        # and clipped by the observation term, rather than using raw geometric Z.
        return torch.cat((local_features, terrain), dim=-1).flatten(1, 2)

    def forward(self, terrain: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        tokens = self._encode_map(terrain)
        query = self.query_projection(proprioception).unsqueeze(1)
        features, _ = self.attention(query, tokens, tokens, need_weights=False)
        return self.output_projection(features.squeeze(1))

    @torch.jit.export
    def get_attention_weights(self, terrain: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        """Return per-head weights as [batch, heads, height, width] for visualization."""
        tokens = self._encode_map(terrain)
        query = self.query_projection(proprioception).unsqueeze(1)
        _, weights = self.attention(query, tokens, tokens, need_weights=True, average_attn_weights=False)
        assert weights is not None
        return weights.reshape(terrain.shape[0], -1, terrain.shape[1], terrain.shape[2])
