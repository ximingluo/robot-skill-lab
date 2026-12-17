# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain difficulty for the pit baseline."""

import torch


def terrain_levels(env, env_ids):
    """Adjust terrain difficulty from climbing or walking performance.

    Pit success advances one level with or without assistance. Only unassisted
    failure with a moving command lowers the level. Other terrains use traveled
    distance relative to tile size and commanded distance.

    Args:
        env: The climbing environment with generated terrain and episode outcomes.
        env_ids: Environment indices selected for reset.

    Returns:
        Mean terrain level across all environments for logging.
    """
    # walking performance
    terrain = env.scene.terrain
    distance = torch.linalg.vector_norm(
        env.scene["robot"].data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=-1
    )
    command = env.command_manager.get_command("base_velocity")[env_ids, :2]
    commanded_distance = torch.linalg.vector_norm(command, dim=-1) * env.max_episode_length_s * 0.5
    moving = torch.linalg.vector_norm(command, dim=-1) >= 0.1

    # terrain-specific promotion and demotion
    pit = env.pit_envs[env_ids]
    assisted = env.assistance_step[env_ids] >= 0
    succeeded = env.succeeded[env_ids]
    walk_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    up = torch.where(pit, succeeded, walk_up)
    down = torch.where(pit, ~succeeded & ~assisted & moving, (distance < commanded_distance) & ~walk_up)

    # update levels and spawn origins
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()


def pit_terrain_levels(env, env_ids):
    """Report the mean level of all pit environments after the terrain update."""
    pit = env.pit_envs
    levels = env.scene.terrain.terrain_levels
    return (levels * pit).sum() / pit.sum().clamp_min(1)
