# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial terrain observations for perceptive locomotion."""

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TerrainMap(ManagerTermBase):
    """Return a finite ray-cast grid in the base frame, in meters.

    Missing cells use the nearest valid height. If all rays miss, use a plane
    at the robot's nominal standing height below the base.
    """

    def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        pattern = sensor.cfg.pattern_cfg
        ray_starts, _ = pattern.func(pattern, env.device)
        self.sample_distances = torch.cdist(ray_starts[:, :2], ray_starts[:, :2])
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
        ray_hits_w = sensor.data.ray_hits_w.torch
        valid_hits = torch.isfinite(ray_hits_w).all(dim=-1)
        root_pos_w = robot.data.root_pos_w.torch[:, None, :]
        # Fill missing world-frame hits before rotating: operations on inf yield NaN.
        base_yaw_quat = yaw_quat(robot.data.root_quat_w.torch)[:, None, :].expand(-1, ray_hits_w.shape[1], -1)
        ray_starts_w = quat_apply(base_yaw_quat, sensor.ray_starts.torch) + sensor.data.pos_w.torch[:, None, :]
        safe_hits_w = torch.where(valid_hits[..., None], ray_hits_w, ray_starts_w)
        invalid_env_ids = (~valid_hits.all(dim=1)).nonzero(as_tuple=False).flatten()
        valid_neighbors = valid_hits[invalid_env_ids]
        distances = self.sample_distances[None].expand(invalid_env_ids.numel(), -1, -1)
        nearest_indices = distances.masked_fill(~valid_neighbors[:, None, :], torch.inf).argmin(dim=-1)
        nearest_heights = safe_hits_w[invalid_env_ids, :, 2].gather(1, nearest_indices)
        fallback_height = root_pos_w[invalid_env_ids, 0, 2:3] - robot.cfg.init_state.pos[2]
        nearest_heights = torch.where(valid_neighbors.any(dim=1, keepdim=True), nearest_heights, fallback_height)
        safe_hits_w[invalid_env_ids, :, 2] = torch.where(
            valid_neighbors, safe_hits_w[invalid_env_ids, :, 2], nearest_heights
        )
        base_quat = robot.data.root_quat_w.torch[:, None, :].expand(-1, ray_hits_w.shape[1], -1)
        points_b = quat_apply_inverse(base_quat, safe_hits_w - root_pos_w)
        return points_b.reshape(env.num_envs, *self.grid_shape, 3)
