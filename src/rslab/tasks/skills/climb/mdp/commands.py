# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands for mixed flat, rough, and pit terrain."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class ClimbVelocityCommand(UniformVelocityCommand):
    """Restrict pit commands to forward travel with world +X heading.

    Other terrain types keep the base velocity sampler. Commands below the minimum
    norm become standing commands until the next resampling.
    """

    def __init__(self, cfg, env):
        """Identify pit environments for terrain-specific command sampling."""
        super().__init__(cfg, env)
        # Identify pit environments to restrict their commands to forward motion and world +X heading.
        generator = env.scene.terrain.cfg.terrain_generator
        weights = [sub.proportion for sub in generator.sub_terrains.values()]
        index = list(generator.sub_terrains).index("pits")
        # terrain_types contains column indices. With curriculum=True, match TerrainGenerator
        # column allocation from cumulative proportions, including its 0.001 offset.
        fraction = env.scene.terrain.terrain_types / generator.num_cols + 0.001
        self.pit_envs = (fraction >= sum(weights[:index]) / sum(weights)) & (
            fraction < sum(weights[: index + 1]) / sum(weights)
        )

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids):
        """Sample base commands, then constrain pit environments to forward travel."""
        super()._resample_command(env_ids)
        # pit commands
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[self.pit_envs[ids]]
        self.vel_command_b[ids, 0] = self.vel_command_b[ids, 0].abs()
        self.vel_command_b[ids, 1:] = 0.0
        self.heading_target[ids] = 0.0
        self.is_heading_env[ids] = True

    def _update_command(self):
        """Apply heading control and suppress near-zero velocity commands."""
        super()._update_command()
        # Keep small commands at zero until the next command resampling.
        self.is_standing_env |= torch.linalg.vector_norm(self.vel_command_b, dim=-1) < self.cfg.min_command_norm
        self.vel_command_b[self.is_standing_env] = 0.0


@configclass
class ClimbVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for mixed-terrain velocity commands."""

    class_type: type[ClimbVelocityCommand] = ClimbVelocityCommand
    min_command_norm: float = 0.1
    """Threshold on the combined [vx, vy, yaw_rate] norm for a standing command."""
