# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spatial terrain observations for perceptive locomotion."""

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_contact_forces_b(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Return each foot's net contact force in the base frame, in sensor selection order."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_w = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]
    quat_w = env.scene[asset_cfg.name].data.root_quat_w.torch
    return quat_apply_inverse(quat_w[:, None, :], forces_w).flatten(1)


def joint_acc(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Joint accelerations in articulation order."""
    return env.scene[asset_cfg.name].data.joint_acc.torch[:, asset_cfg.joint_ids]


class RMAObservations(ManagerTermBase):
    """Newton dynamics parameters and quantized terrain height beneath the feet.

    * Base mass.
    * Center of mass in the base link frame.
    * Joint stiffness and damping.
    * Mean collider friction coefficient.
    * Maximum terrain height beneath the feet, relative to the environment origin
      and quantized to 0.1 m.
    """

    def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params["asset_cfg"].name]
        model = env.sim.physics_manager.get_model()
        self.friction = wp.to_torch(robot._root_view.get_attribute("shape_material_mu", model)[:, 0])

    def __call__(self, env, asset_cfg: SceneEntityCfg, feet_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg | None):
        robot = env.scene[asset_cfg.name]
        stiffness = torch.cat([actuator.stiffness for actuator in robot.actuators.values()], dim=-1)
        damping = torch.cat([actuator.damping for actuator in robot.actuators.values()], dim=-1)
        friction = self.friction.mean(dim=-1, keepdim=True)
        local_height = self._terrain_height(env, feet_cfg, sensor_cfg)
        return torch.cat(
            (
                robot.data.body_mass.torch[:, asset_cfg.body_ids],
                robot.data.body_com_pos_b.torch[:, asset_cfg.body_ids].flatten(1),
                stiffness,
                damping,
                friction,
                local_height,
            ),
            dim=-1,
        )

    @staticmethod
    def _terrain_height(env, feet_cfg, sensor_cfg):
        if sensor_cfg is None:
            return env.scene.env_origins.new_zeros((env.num_envs, 1))

        feet = env.scene[feet_cfg.name].data.body_link_pos_w.torch[:, feet_cfg.body_ids]
        hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w.torch
        distances = (feet[:, :, None, :2] - hits[:, None, :, :2]).square().sum(dim=-1)
        indices = distances.argmin(dim=-1)
        heights = hits[:, :, 2].gather(1, indices) - env.scene.env_origins[:, 2:3]
        return (heights * 10.0).round().amax(dim=-1, keepdim=True) / 10.0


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
