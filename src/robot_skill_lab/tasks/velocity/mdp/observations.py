# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial terrain observations for perceptive locomotion."""

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TerrainMap(ManagerTermBase):
    """Return a ray-cast grid as robot-frame XYZ coordinates in meters."""

    def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        pattern = sensor.cfg.pattern_cfg
        ray_starts, _ = pattern.func(pattern, "cpu")
        num_x = ray_starts[:, 0].unique().numel()
        num_y = ray_starts[:, 1].unique().numel()
        # Match the sensor's flattening order, including non-square grids.
        self.grid_shape = (num_y, num_x) if pattern.ordering == "xy" else (num_x, num_y)

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]
        relative_hits = sensor.data.ray_hits_w.torch - robot.data.root_pos_w.torch[:, None, :]
        base_quat = robot.data.root_quat_w.torch[:, None, :].expand(-1, relative_hits.shape[1], -1)
        # The scanner is yaw-aligned, but AME consumes points in the full base frame.
        # Subtract the robot origin, not the elevated ray origin: flat ground has
        # negative z at nominal standing height, without an arbitrary height offset.
        points_b = quat_apply_inverse(base_quat, relative_hits)
        return points_b.reshape(env.num_envs, *self.grid_shape, 3)
