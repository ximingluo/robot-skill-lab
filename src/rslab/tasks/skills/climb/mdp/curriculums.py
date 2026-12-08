# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain difficulty for the pit baseline."""

import torch


def terrain_levels(env, env_ids):
    """Adjust terrain difficulty from climbing or walking performance.

    Pit environments advance after unassisted success and regress after unassisted
    failure with a moving command. Assisted pit episodes keep their level. Other
    terrains use traveled distance relative to tile size and commanded distance.

    The initial reset only reports the level; later calls also update environment origins.

    Args:
        env: The climbing environment with generated terrain and episode outcomes.
        env_ids: Environment indices selected for reset.

    Returns:
        Mean terrain level across all environments for logging.
    """
    # No episode has completed at the initial reset.
    if env.common_step_counter == 0:
        return env.scene.terrain.terrain_levels.float().mean()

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
    up = torch.where(pit, env.succeeded[env_ids] & ~assisted, distance > terrain.cfg.terrain_generator.size[0] / 2)
    down = torch.where(pit, ~env.succeeded[env_ids] & ~assisted & moving, (distance < commanded_distance) & ~up)

    # update levels and spawn origins
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()
