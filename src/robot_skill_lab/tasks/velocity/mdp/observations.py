# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial terrain observations for perceptive locomotion."""

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class HeightMap(ManagerTermBase):
    """Return centered relative heights, optionally with base-yaw XY coordinates."""

    def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        pattern = sensor.cfg.pattern_cfg
        ray_starts, _ = pattern.func(pattern, env.device)
        num_x = ray_starts[:, 0].unique().numel()
        num_y = ray_starts[:, 1].unique().numel()
        # Match the sensor's flattening order, including non-square grids.
        self.grid_shape = (num_y, num_x) if pattern.ordering == "xy" else (num_x, num_y)

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        height_offset: float = 0.5,
        include_xy: bool = False,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]

        # The yaw-aligned grid already defines each cell's XY position. Retain only
        # vertical clearance relative to the base, independent of world elevation.
        # Use the base height explicitly: the ray origins are offset far above it.
        base_height = robot.data.root_pos_w.torch[:, 2:3]
        terrain_height = sensor.data.ray_hits_w.torch[..., 2]
        relative_heights = base_height - terrain_height - height_offset

        # Match the reference height-scan convention: sanitize missing hits, then
        # clip the centered clearance to a bounded range in meters.
        relative_heights = torch.nan_to_num(relative_heights, nan=0.0, posinf=1.0, neginf=-1.0)
        relative_heights = relative_heights.clamp(-1.0, 1.0)
        height_map = relative_heights.reshape(env.num_envs, *self.grid_shape, 1)
        if not include_xy:
            return height_map

        # Vertical rays on a yaw-aligned grid keep their local XY coordinates,
        # including when they miss the terrain.
        local_xy = sensor.ray_starts.torch[..., :2].reshape(env.num_envs, *self.grid_shape, 2)
        return torch.cat((local_xy, height_map), dim=-1)
