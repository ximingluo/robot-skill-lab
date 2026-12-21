# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the velocity-tracking locomotion environments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import TerrainImporter


class modify_reward_weight_half_life(ManagerTermBase):
    """Approach the configured reward weight exponentially from zero.

    The half-life is measured in PPO iterations of 24 environment steps each.
    Updates use the global step counter; ``offset_iterations`` can carry resumed progress.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # preserve the configured target before applying the initial weight
        term_name = cfg.params["term_name"]
        self._term_cfg = env.reward_manager.get_term_cfg(term_name)
        self._target_weight = self._term_cfg.weight
        # init weight fron zero
        self._term_cfg.weight = 0.0
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        half_life_iterations: int,
        offset_iterations: int = 0,
    ) -> None:
        # When resuming training, manually set offset_iterations to the completed training iterations.
        iterations = env.common_step_counter / 24 + offset_iterations
        # update weight
        fraction = 1.0 - 2.0 ** (-iterations / half_life_iterations)
        self._term_cfg.weight = self._target_weight * fraction
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)


def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on the distance the robot walked when commanded to move at a desired velocity.

    This term is used to increase the difficulty of the terrain when the robot walks far enough and decrease the
    difficulty when the robot walks less than half of the distance required by the commanded velocity.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


class upstairs_terrain_levels(ManagerTermBase):
    """Report the mean level of all uphill stair environments after the terrain update."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        self._env_ids = None
        if generator is None or not generator.curriculum or "pyramid_stairs_inv" not in generator.sub_terrains:
            return

        # The inverted pyramid starts at the bottom. Curriculum columns stay fixed when levels change.
        weights = [sub.proportion for sub in generator.sub_terrains.values()]
        index = list(generator.sub_terrains).index("pyramid_stairs_inv")
        lower = sum(weights[:index]) / sum(weights)
        upper = sum(weights[: index + 1]) / sum(weights)
        # Match TerrainGenerator's offset when assigning columns by cumulative proportion.
        fraction = terrain.terrain_types / generator.num_cols + 0.001
        self._env_ids = torch.where((fraction >= lower) & (fraction < upper))[0]

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> torch.Tensor | None:
        if self._env_ids is None or self._env_ids.numel() == 0:
            return None
        return env.scene.terrain.terrain_levels[self._env_ids].float().mean()
