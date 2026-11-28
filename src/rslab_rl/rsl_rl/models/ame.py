# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-conditioned attention over local terrain features."""

import torch
from rsl_rl.utils import resolve_nn_activation
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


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
        # Export stays in full precision; autocast/backend contexts are runtime-only.
        if torch.jit.is_scripting():
            return self._encode(terrain, proprioception)
        return self._encode_with_autocast(terrain, proprioception)

    @torch.jit.unused
    def _encode_with_autocast(self, terrain: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
        # RTX 4090, PyTorch 2.11.0+cu130: full AME forward + backward, batch 24576,
        # 187 map tokens, one query, embedding dimension 64; median of five runs
        # after warmup. Another training job shared the GPU, so these are local
        # comparisons, not isolated benchmarks or whole-PPO iteration timings.
        # Precision / heads / backend        Time       Peak allocated memory
        # FP32 / 16 / memory-efficient       401 ms      13.52 GiB
        # FP32 / 16 / math                   227 ms       8.55 GiB
        # BF16 / 16 / Flash                  190 ms      12.19 GiB
        # BF16 / 16 / math                   159 ms       7.70 GiB
        # BF16 /  4 / math                   147 ms       7.24 GiB
        # BF16 /  4 / Flash                  120 ms       5.35 GiB
        # BF16 /  4 / memory-efficient       119 ms       5.31 GiB
        # BF16 /  4 / cuDNN                  107 ms       4.88 GiB
        # BF16 cuDNN and memory-efficient reject the 4-dimensional heads at 16
        # heads: their head dimension must be divisible by eight in this setup.
        # Flash supports them, but padded backward workspaces are costly for a
        # single query and tiny heads; fusion is not automatically faster here.
        #
        # AME's authors report that fewer than 16 heads did not work in their
        # experiments (no quantitative head-count ablation in the tuning guide):
        # https://github.com/zita-ch/techblogs/blob/main/2026-03-28-AME%20Tuning%20Guide.md
        # Keep their 16-head architecture rather than trading representation for
        # speed. BF16 + math is the measured compromise for this configuration;
        # it changes numerical execution, not the number of attention heads.
        #
        # Scope BF16 to CUDA training (including rollout); policy/value heads keep
        # their original precision, and evaluation/export remain full precision.
        autocast = torch.autocast(
            device_type=terrain.device.type,
            dtype=torch.bfloat16,
            enabled=terrain.is_cuda and self.training,
        )
        with sdpa_kernel(SDPBackend.MATH), autocast:
            features = self._encode(terrain, proprioception)
        return features.to(proprioception.dtype)

    def _encode(self, terrain: torch.Tensor, proprioception: torch.Tensor) -> torch.Tensor:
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
