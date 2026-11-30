# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for climb skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_climb(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    target_position: torch.Tensor,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist climbing by setting the root linear and pitch velocities toward a target.

    The target positions have shape (num_envs, 3) and are relative to each environment origin in
    world-aligned axes, in meters. Horizontal velocity is proportional to the position error. Upward
    velocity is computed from the remaining height using a ballistic estimate with world -Z gravity.
    Pitch velocity corrects the projected-gravity pitch error toward zero. The corrections are scaled
    by ``strength``, with horizontal and pitch velocities limited to 3 m/s and 3 rad/s, respectively.

    The task must stop applying this term after the robot regains support on the platform.
    """
    # -- selection
    # TODO: Select slipping environments using platform geometry and foot states.

    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    target = env.scene.env_origins[env_ids] + target_position[env_ids]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    # compute the assisted linear velocity
    position_error = target - asset.data.root_pos_w.torch[env_ids]
    velocity[:, :2] = (5.0 * strength * position_error[:, :2]).clamp(-3.0, 3.0)
    velocity[:, 2] = strength * torch.sqrt(2.0 * -env.cfg.sim.gravity[2] * position_error[:, 2].clamp_min(0.0))
    # compute the pitch error
    gravity = asset.data.projected_gravity_b.torch[env_ids]
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    quat = asset.data.root_quat_w.torch[env_ids]
    # transform angular velocity into the body frame
    angular_velocity = math_utils.quat_apply_inverse(quat, velocity[:, 3:])
    # set the assisted pitch velocity
    angular_velocity[:, 1] = (-6.0 * strength * pitch).clamp(-3.0, 3.0)
    # transform angular velocity into the world frame
    velocity[:, 3:] = math_utils.quat_apply(quat, angular_velocity)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
