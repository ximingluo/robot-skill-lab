# Copyright (c) 2026, ximingluo.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity assistance events for balance skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def assist_balance(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    target_pitch: float,
    strength: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Assist balancing toward a target pitch angle, in radians.

    The pitch angle is measured from projected gravity. Body-frame pitch velocity is proportional to
    the wrapped angle error and limited to 3 rad/s. The velocity correction is scaled by ``strength``
    and released within 0.05 rad of the target.
    """
    # -- assistance
    # extract the used quantities
    asset = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    quat = asset.data.root_quat_w.torch[env_ids]
    # compute the pitch error from projected gravity
    gravity = asset.data.projected_gravity_b.torch[env_ids]
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    pitch_error = math_utils.wrap_to_pi(target_pitch - pitch)
    # correct pitch velocity in the body frame
    angular_velocity = math_utils.quat_apply_inverse(quat, velocity[:, 3:])
    pitch_velocity = (5.0 * pitch_error).clamp(-3.0, 3.0)
    angular_velocity[:, 1] += strength * (pitch_velocity - angular_velocity[:, 1]) * (pitch_error.abs() > 0.05)
    velocity[:, 3:] = math_utils.quat_apply(quat, angular_velocity)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
