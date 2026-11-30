# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for flip skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_flip(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    target_height: float,
    target_angle: torch.Tensor,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist a backflip toward a target height and remaining rotation.

    The target height is relative to the environment origin, in meters. The remaining angle contains
    positive backflip angles in radians for all environments and must be updated by the caller.
    Assistance only increases insufficient upward and backward pitch velocities while the angle is
    positive. It does not brake the robot or control landing.
    """
    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    quat = asset.data.root_quat_w.torch[env_ids]
    angle = target_angle[env_ids]
    # assist ascent using the remaining height
    height_error = target_height + env.scene.env_origins[env_ids, 2] - asset.data.root_pos_w.torch[env_ids, 2]
    vertical_velocity = torch.sqrt(-2.0 * env.cfg.sim.gravity[2] * height_error.clamp_min(0.0))
    velocity[:, 2] += (
        strength * (vertical_velocity - velocity[:, 2]).clamp_min(0.0) * (height_error > 0.0) * (angle > 0.0)
    )
    # assist backward rotation in the body frame
    angular_velocity = math_utils.quat_apply_inverse(quat, velocity[:, 3:])
    pitch_velocity = (5.0 * angle).clamp(0.0, 8.0)
    angular_velocity[:, 1] -= strength * (pitch_velocity + angular_velocity[:, 1]).clamp_min(0.0) * (angle > 0.0)
    velocity[:, 3:] = math_utils.quat_apply(quat, angular_velocity)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
